"""Reconstruct raw text + gold sentence-end offsets from UD conllu files.

Faithful Python port of UD's official `conllu_to_text.pl` (the protocol behind
the anySeg benchmark):
- Rebuilds text from token FORMS, honoring SpaceAfter=No. The `# text`
  comment is ignored, exactly like the Perl script. Multiword-token range
  lines contribute the SURFACE form; covered word lines are skipped.
- Sentences with no `newdoc`/`newpar` marker continue the same paragraph:
  sentences are joined by whatever spacing the forms imply (usually a single
  space; adjacent when SpaceAfter=No). Marked sentences start a new
  paragraph, separated by ONE blank line.
- Lines wrap at ~80 chars at word boundaries; the wrap REPLACES the space
  with a newline (length-preserving). Single newlines are therefore noise:
  only blank lines (`\\n\\n`) are true paragraph breaks.
- `NewPar=Yes` in MISC starts a new paragraph mid-sentence.

Because wrapping is length-preserving and paragraph breaks are only ever
emitted before future content, the final text position of a sentence's last
character can be tracked analytically during emission.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

RE_NEWPAR = re.compile(r"^#\s*newpar(\s|$)", re.IGNORECASE)
RE_NEWDOC = re.compile(r"^#\s*newdoc(\s|$)", re.IGNORECASE)
RE_ID_TOK = re.compile(r"^(\d+)\t")
RE_ID_MWT = re.compile(r"^(\d+)-(\d+)\t")
WRAP_LIMIT = 80


@dataclass
class TokenCtx:
    """Surface token context passed to the optional `on_token` hook.

    A hook receives one TokenCtx per surface token (plain token or
    multiword-token surface) and returns the form to emit, or None to drop
    the token. With the default hook (None) ConlluToText behaves exactly as
    before.
    """

    form: str                # surface form (MWT surface or plain form)
    covered_upos: list[str]  # plain: [UPOS] of the token; MWT: UPOS of each covered word
    misc: list[str]          # MISC items of the surface line (e.g. SpaceAfter=No)
    is_mwt: bool             # True if the surface is a multiword token


@dataclass
class BuiltText:
    text: str
    sentences: list[str]
    gold: set[int]  # sentence-end offsets (char positions into `text`)

    def stats(self) -> dict:
        return {
            "chars": len(self.text),
            "sentences": len(self.sentences),
            "paragraphs": self.text.count("\n\n") + 1,
        }


class ConlluToText:
    """Exact port of conllu_to_text.pl (non-Chinese branch).

    If `on_token` is given, it must return the (possibly transformed) surface
    form to emit, or None to drop the token. Dropped tokens follow one
    spacing rule (v219 variants): keep track of the "gap" between the last
    emitted character and the next emission; if the uncorrupted text had
    whitespace anywhere in the gap (the SpaceAfter of any dropped or
    surviving token inside it), exactly one space is emitted between the
    two surviving characters, and never more than one (no double spaces,
    no gluing words that whitespace separated before). Whitespace at the
    start of a line is suppressed (the clean builder never emits leading
    spaces) and a paragraph break always erases the open gap. A sentence
    whose every token is dropped disappears (counted in
    `dropped_sentences`), as does a paragraph left empty by drops (counted
    in `dropped_paragraphs`). With the default `on_token=None` the code path
    and output are byte-identical to the original port (scripts/check_port.py
    verifies this against the Perl script).
    """

    def __init__(self, wrap: bool = True, on_token=None):
        self.wrap = wrap
        self.on_token = on_token
        self.out: list[str] = []
        self.n_out = 0  # chars emitted to out
        self.out_tail = ""  # last few chars of emitted stream (for ws-run checks)
        self.buffer = ""
        self.ftext = ""
        self.newpar = False
        self.newdoc = False
        self.start = True
        self.nobreaknow = False
        self.mwtlast = None
        self.sentences: list[str] = []
        self.gold: list[int] = []
        # --- state only used when on_token is set -------------------------
        # ws gap between the last emitted character and the next emission:
        # `gap_ws` = the uncorrupted text has whitespace somewhere in the
        # current gap; `gap_done` = that single space was already written.
        # Multiple dropped tokens in one gap collapse to one space, and a
        # paragraph break erases the gap.
        self.gap_ws = False
        self.gap_done = False
        self.dropped_sentences = 0
        self.dropped_paragraphs = 0
        self.sentence_positions: list[int | None] = []  # end offset per
                                                         # original sentence,
                                                         # None if dropped
        self._mwt_pending = None         # (form, misc) awaiting covered words
        self._mwt_upos: list[str] = []

    # ---- perl helpers -------------------------------------------------
    def _emit(self, s: str) -> None:
        self.out.append(s)
        self.n_out += len(s)
        self.out_tail = (self.out_tail + s)[-8:]

    def _paragraph_break_if_needed(self) -> None:
        if not self.start and (self.newpar or self.newdoc):
            if self.on_token is None:
                if self.buffer:
                    self._emit(self.buffer + "\n")
                    self.buffer = ""
                self._emit("\n")
            else:
                # corrupted variant: a paragraph left empty by dropped
                # tokens vanishes (no blank line), and is counted.
                # NOTE: no gap reset here - this break fires at the START
                # of _end_sentence, BEFORE the current sentence's own
                # trailing space materialization; the open gap still
                # describes the ws after the current sentence's last
                # char. Line starts are protected by the suppression in
                # _emit_token (a paragraph's first content never gets a
                # leading space).
                if self.buffer:
                    self._emit(self.buffer + "\n")
                    self.buffer = ""
                    self._emit("\n")
                else:
                    self.dropped_paragraphs += 1

    def _flush_lines(self) -> None:
        if not self.wrap:
            return
        while len(self.buffer) >= WRAP_LIMIT:
            ilast = None
            i = 0
            buf = self.buffer
            n = len(buf)
            while i < n:
                if i > WRAP_LIMIT and ilast is not None:
                    break
                if buf[i].isspace():
                    ilast = i
                i += 1
            if ilast is not None and ilast > 0:
                self._emit(buf[:ilast] + "\n")
                self.buffer = buf[ilast + 1:]
            else:
                if self.nobreaknow:
                    return
                self._emit(buf + "\n")
                self.buffer = ""

    def _mid_sentence_newpar(self) -> None:
        self._paragraph_break_if_needed()
        if (self.on_token is not None and self.ftext and self.gap_ws
                and not self.gap_done):
            self.ftext += " "  # trailing space the clean text would have
        self.buffer += self.ftext
        self._flush_lines()
        self._emit(self.buffer + "\n\n")
        self.buffer = ""
        self.start = False
        self.newpar = False
        self.newdoc = False
        self.ftext = ""
        if self.on_token is not None:
            self.gap_ws = False   # paragraph break closes the gap
            self.gap_done = False

    # ---- main loop ----------------------------------------------------
    def _word(self, form: str, misc: list[str]) -> None:
        if "NewPar=Yes" in misc:
            self._mid_sentence_newpar()
        self.ftext += form
        if "SpaceAfter=No" in misc:
            self.nobreaknow = True
        else:
            self.nobreaknow = False
            self.ftext += " "

    def _emit_token(self, form: str, misc: list[str],
                    covered_upos: list[str], is_mwt: bool) -> None:
        """Corruption-mode emission (on_token set). Byte-identical to
        _word for an identity hook; handles dropped/transformed forms."""
        if "NewPar=Yes" in misc:
            self._mid_sentence_newpar()
        ctx = TokenCtx(form=form, covered_upos=covered_upos,
                       misc=misc, is_mwt=is_mwt)
        out = self.on_token(ctx)  # type: ignore[misc]
        sa = "SpaceAfter=No" not in misc
        self.nobreaknow = not sa
        if not out:
            # dropped token: remember the whitespace that followed it
            self.gap_ws = self.gap_ws or sa
            return
        if self.gap_ws and not self.gap_done:
            if self.ftext:
                self.ftext += " "
            elif self.buffer:
                # join space to the previous sentence's buffered content
                self.buffer += " "
            # else: start of a line - the clean builder never emits
            # leading spaces; the gap is suppressed
        self.ftext += out
        self.gap_ws = sa
        self.gap_done = False
        return

    def _resolve_mwt(self) -> None:
        """Emit a deferred multiword-token surface (defensive)."""
        if self._mwt_pending is not None:
            form, misc = self._mwt_pending
            self._mwt_pending = None
            upos, self._mwt_upos = self._mwt_upos, []
            self._emit_token(form, misc, upos, is_mwt=True)

    def _end_sentence(self) -> None:
        if self.on_token is not None and self._mwt_pending is not None:
            self._resolve_mwt()
        self._paragraph_break_if_needed()
        if self.on_token is not None:
            if not self.ftext:
                # every token dropped: the sentence disappears
                self.dropped_sentences += 1
                self.sentence_positions.append(None)
                self.start = False
                self.newpar = False
                self.newdoc = False
                self.mwtlast = None
                return  # the open ws gap carries across to the next
                        # sentence (still one gap: never double spaces)
            if self.gap_ws and not self.gap_done:
                self.ftext += " "  # trailing/join space the clean text has
                self.gap_done = True
        self.buffer += self.ftext
        self._flush_lines()
        self.sentences.append(self.ftext.rstrip())
        # At this moment `out+buffer` ends with this sentence's last char
        # followed by at most one trailing whitespace char (the joining
        # space or the wrap newline that replaced it). Everything emitted
        # is a prefix of the final text, so the boundary is simply the
        # stream length minus the trailing whitespace run.
        tail = self.out_tail + self.buffer
        t_ws = len(tail) - len(tail.rstrip())
        end_pos = self.n_out + len(self.buffer) - t_ws
        self.gold.append(end_pos)
        assert end_pos > (self.gold[-2] if len(self.gold) > 1 else -1), (
            f"non-increasing gold at {end_pos}: {self.ftext[-30:]!r}"
        )
        if self.on_token is not None:
            self.sentence_positions.append(end_pos)
        self.start = False
        self.newpar = False
        self.newdoc = False
        self.ftext = ""
        self.mwtlast = None

    def feed(self, line: str) -> None:
        if not line:
            self._end_sentence()
            return
        if line.startswith("#"):
            if RE_NEWPAR.match(line):
                self.newpar = True
            elif RE_NEWDOC.match(line):
                self.newdoc = True
            return
        m = RE_ID_MWT.match(line)
        if m:
            self.mwtlast = int(m.group(2))
            fields = line.split("\t")
            misc = fields[9].split("|") if len(fields) > 9 else []
            if self.on_token is None:
                self._word(fields[1], misc)
            else:
                # defer emission until the covered words' UPOS are known
                if self._mwt_pending is not None:
                    self._resolve_mwt()
                self._mwt_pending = (fields[1], misc)
                self._mwt_upos = []
            return
        m = RE_ID_TOK.match(line)
        if m:
            tid = int(m.group(1))
            if self.mwtlast is not None and tid <= self.mwtlast:
                if (self.on_token is not None
                        and self._mwt_pending is not None):
                    fields = line.split("\t")
                    if len(fields) > 3 and fields[3]:
                        self._mwt_upos.append(fields[3])
                    if tid == self.mwtlast:
                        self._resolve_mwt()
                return  # child of an MWT range; surface form already added
            self.mwtlast = None
            fields = line.split("\t")
            misc = fields[9].split("|") if len(fields) > 9 else []
            if self.on_token is None:
                self._word(fields[1], misc)
            else:
                if self._mwt_pending is not None:
                    self._resolve_mwt()
                self._emit_token(fields[1], misc,
                                 [fields[3] if len(fields) > 3 else ""],
                                 is_mwt=False)
            return
        # other lines (empty nodes "0.x", stray text) ignored

    def finish(self) -> tuple[str, list[str], list[int]]:
        if self.ftext:  # file without trailing blank line
            self._end_sentence()
        if self.buffer:  # perl: final flush prints remaining buffer + "\n"
            self._emit(self.buffer + "\n")
            self.buffer = ""
        return "".join(self.out), self.sentences, self.gold


def build_from_conllu(paths: list[Path], wrap: bool = True) -> BuiltText:
    conv = ConlluToText(wrap=wrap)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                conv.feed(raw.rstrip("\n"))
    text, sentences, gold = conv.finish()
    return BuiltText(text=text, sentences=sentences, gold=set(gold))


def segments_to_offsets(text: str, segments: list[str]) -> set[int]:
    """Map ordered segments back to sentence-end offsets in `text`.

    Whitespace-tolerant: runs of whitespace in the text (wrapping newlines,
    paragraph breaks, joining spaces) match a single space in the segment.
    Boundary = position after the segment's last non-whitespace character.
    """
    offsets: list[int] = []
    i, L = 0, len(text)
    for seg in segments:
        s_idx, s_len = 0, len(seg)
        # skip whitespace before the segment
        while i < L and text[i].isspace():
            i += 1
        last_nonspace_i = -1
        while s_idx < s_len:
            ch = seg[s_idx]
            if ch.isspace():
                while s_idx < s_len and seg[s_idx].isspace():
                    s_idx += 1
                if s_idx >= s_len:
                    break  # trailing whitespace of the segment
                while i < L and text[i].isspace():
                    i += 1
                continue
            if i < L and text[i] == ch:
                last_nonspace_i = i
                i += 1
                s_idx += 1
            else:
                raise ValueError(
                    f"segment mismatch at text pos {i}: expected {ch!r}, "
                    f"got {text[i] if i < L else 'EOF'!r} "
                    f"(context: {text[max(0, i - 40): i + 20]!r})"
                )
        if last_nonspace_i >= 0:
            offsets.append(last_nonspace_i + 1)
    return set(offsets)


def save_built(out_dir: Path, built: BuiltText) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "text.txt").write_text(built.text, encoding="utf-8")
    (out_dir / "sentences.json").write_text(
        json.dumps(built.sentences, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "gold.json").write_text(json.dumps(sorted(built.gold)), encoding="utf-8")


def load_built(split_dir: Path) -> BuiltText:
    text = (split_dir / "text.txt").read_text(encoding="utf-8")
    sentences = json.loads((split_dir / "sentences.json").read_text(encoding="utf-8"))
    gold = set(json.loads((split_dir / "gold.json").read_text(encoding="utf-8")))
    return BuiltText(text=text, sentences=sentences, gold=gold)
