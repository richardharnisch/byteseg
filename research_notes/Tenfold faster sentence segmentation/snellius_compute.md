# Snellius (SURF national supercomputer) as a compute platform for a small UvA NLP project

Research date: 26 November 2026. All figures come from SURF's live User Knowledge Base (servicedesk.surf.nl wiki, current as accessed Nov 2026 — the wiki pages themselves are undated, so re-check the cited URLs before committing to numbers), official SURF/NWO pages, and clearly-labelled secondary sources (UvA/VU course and lab guides). Every number carries its URL; unknowns are marked as gaps rather than estimated.

---

## 1. Hardware as of 2026 (GPU and CPU partitions)

### Takeaway
For distillation work there are three GPU options: `gpu_h100` (88 nodes, 4× H100 94 GiB), `gpu_a100` (63 nodes, 4× A100 40 GiB), and the cheap but tiny `gpu_mig` (4 nodes, 8 A100 MIG slices of ~20 GiB). CPU-side timing baselines run on `genoa` (737 thin nodes, 192 cores, AMD EPYC 9654) or `rome` (521 nodes, 128 cores, AMD EPYC 7H12). Whole exclusive nodes are possible (`--exclusive`), which matters for clean benchmarks.

### Cited findings
**Partitions table (Snellius partitions page, SURF User Knowledge Base):** — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions)

| Partition | Nodes | Cores/node | GPUs/node | Available GiB RAM/node | Smallest allocation | SBU weight (per core- or GPU-hour) |
|---|---|---|---|---|---|---|
| rome (thin) | 521 | 128 | – | 224 | 1/8 node: 16 cores + 28 GiB | 1.0 |
| genoa (thin) | 737 | 192 | – | 336 | 1/8 node: 24 cores + 42 GiB | 1.0 |
| fat_rome | 72 | 128 | – | 960 | 1/8 node: 16 cores + 120 GiB | 1.5 |
| fat_genoa | 48 | 192 | – | 1440 | 1/8 node: 24 cores + 180 GiB | 1.5 |
| himem_4tb | 2 | 128 | – | 3840 | 1/8 node: 16 cores + 480 GiB | 2.0 |
| himem_8tb | 2 | 128 | – | 7680 | 1/8 node: 16 cores + 960 GiB | 3.0 |
| gpu_a100 | 63 | 72 | 4 | 480 | 1/4 node: 18 cores + 1 GPU + 120 GiB | 128 (per GPU-hour) |
| gpu_h100 | 88 | 64 | 4 | 720 | 1/4 node: 16 cores + 1 GPU + 180 GiB | 192 (per GPU-hour) |
| gpu_mig | 4 | 72 | 8 (MIG) | 480 | 1/8 node: 9 cores + 1 MIG GPU + 60 GiB | 64 (per MIG-hour) |
| gpu_vis (A100) | 63 | 72 | 4 | 480 | 1/4 node | 128 |
| staging | 10 | 16 cores / 32 SMT threads | – | 224 | 1 thread + 7 GiB | 2.0 (per thread) |
| cbuild | 10 | 16 cores / 32 SMT threads | – | 224 | 1 thread + 7 GiB | 2.0 (per thread) |

- "Available GiB RAM/node" is what a job may request (excludes OS-reserved memory) — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions)
- GPU node internals: `gcn` (A100) = Lenovo SD650-N v2, 2× Intel Xeon Platinum 8360Y (2.4 GHz, Speed Select SKU), 72 cores, 512 GiB DRAM, 4× NVIDIA A100 40 GiB HBM2 (5 active memory stacks per GPU). `gcn` (H100) = Lenovo SD665-N V3, 2× AMD EPYC 9334 (2.7 GHz), 64 cores, 768 GiB DDR5, 4× NVIDIA H100 SXM5 94 GiB HBM2e — [Snellius hardware](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660208/Snellius+hardware); the 88-node H100 expansion went live 11 July 2024 ("from 15 to almost 38 PFlop/s") — [Source](https://www.surf.nl/en/news/gpu-expansion-of-supercomputer-snellius-enables-even-faster-data-processing-for-dutch)
- Thin CPU nodes: rome = AMD EPYC 7H12 2.6 GHz, 128 cores, 256 GiB DRAM; genoa = AMD EPYC 9654 2.4 GHz, 192 cores, 384 GiB DDR5 (subset of 72 genoa nodes has 6.4 TB NVMe local scratch) — [Snellius hardware](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660208/Snellius+hardware). Top500 corroborates the H100 nodes (SD665-N V3, EPYC 9334, RHEL 9.x) — [Source](https://www.top500.org/system/180316/)
- Interconnect: single InfiniBand fabric, HDR100 fat-tree base; H100 nodes have 4× NDR200 ConnectX-7, A100 nodes 2× HDR200 ConnectX-6 — [Snellius hardware](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660208/Snellius+hardware)
- Node-local NVMe scratch (`/scratch-node`) exists on all fat nodes, a subset of thin nodes, and a subset of GPU nodes (36 of 72 A100 nodes with 7.68 TB PM983; 22 of 88 H100 nodes); request with `#SBATCH --constraint=scratch-node` — [Snellius filesystems](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius+filesystems)
- Reference GPU performance numbers measured by SURF (`dcgmproftester12`, `nccl-tests`): A100 = 250 TFLOPS tensor FP16, 1.3 TiB/s DRAM, NvLink bus BW 213 GiB/s; H100 = 660 TFLOPS, 2.1 TiB/s DRAM, 355 GiB/s NvLink — [Snellius hardware](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660208/Snellius+hardware) (useful sanity targets when checking your own benchmark throughput)
- **Exclusive nodes:** single-node jobs run on a **shared node by default**; Slurm explicitly prints "Add --exclusive if you want to use a node exclusively" (a full node = 128 cores / 229376 MiB on rome, shared by up to 8 jobs) — [Interactive jobs](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660230/Interactive+jobs). Multi-node jobs always get exclusive nodes regardless of requested cores — [Shared usage accounting](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974114/Shared+usage+accounting)
- Interactive GPU development node `int3`: shared A100 MIG slices; requires `gpu` partition access and ≥1 SBU of GPU budget; host jobs killed after 15 minutes; meant for sanity checks, not production — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/74225195/Interactive+development+GPU+node)
- There is **no newer GPU partition** than H100 as of Nov 2026 (partitions list above); the "next" GPUs with RTX cores are a SURF Research Cloud thing, expected second half of 2026 there, not on Snellius — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/1474750/Visualization+software+and+hardware+in+Snellius)

### Inferences
- For clean GPU timing, request the full node (`--exclusive`) or verify sharing effects: by default up to 4 jobs share a GPU node (1/4-node granularity), so other users' CPU/PCIe/network traffic can pollute measurements.
- A100 (40 GiB) vs H100 (94 GiB): a distilled multilingual segmenter (encoder ≤ a few hundred M params) fits easily on one A100; H100 is only worth 1.5× the SBU rate if compute-bound (H100 ≈ 2.6× the A100's measured tensor TFLOPS).
- `gpu_mig` (64 SBU/h, ~20 GiB slice, only 4 nodes) is the cheapest GPU route for tiny fine-tunes, but its limited node count and shared-MIG neighbours make it a poor choice for benchmarking; partitions page lists it alongside the rest — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions)

### Gaps
- **CPU frequency/turbo/pinning policy is not documented** anywhere in SURF's public docs that I could find. The hardware page only lists base clocks (EPYC 7H12 2.6 GHz, EPYC 9654 2.4 GHz, EPYC 9334 2.7 GHz, Xeon 8360Y 2.4 GHz). Whether turbo/boost is enabled, whether frequency is pinned, or how to pin cores for `likwid`/`perf` style measurement is unknown → assume boost variability and measure CPU-side timing with repetitions; ask SURF servicedesk (servicedesk@surf.nl) if it matters. (Note: the hardware page's own "Phase 3" sub-table shows "2.1 GHz" for the EPYC 9334, contradicting the 2.7 GHz in its current node table — treat clock docs with caution — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660208/Snellius+hardware))

---

## 2. Accounting: SBO rates, minimum units, partial-node charging

### Takeaway
Charge = (SBU weight) × (units: cores or GPUs) × (actual wall-clock hours), rounded up for single-node jobs to 1/8 node (CPU) or 1/4 node (GPU). A100 = 128 SBU/GPU-hour, H100 = 192 SBU/GPU-hour, MIG = 64, CPU thin nodes = 1 SBU/core-hour. The institutional tariff is €17 per 1,000 SBU (excl. VAT, 2026 brochure).

### Cited findings
- GPU accounting is per GPU: "1 A100 GPU for 1 hour = 1 × 128 × 1 = 128 SBUs"; a full H100 node for a day = 4 × 192 × 24 = 18,432 SBUs — [Snellius accounting tables (old partitions/accounting page revision, values identical to current partitions page)](https://servicedesk.surf.nl/wiki/plugins/viewsource/viewpagesrc.action?pageId=174457578); current weights at [Snellius partitions](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions). Full-node hourly: gcn_a100 = 512 SBU, gcn_h100 = 768 SBU, MIG = 512 SBU/node — same source.
- CPU accounting weights: thin 1.0 (rome 128 SBUs/full node/hour; genoa 192), fat 1.5, himem_4tb 2.0, himem_8tb 3.0, service nodes 2.0/thread-hour — [Snellius partitions](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions) and [accounting tables](https://servicedesk.surf.nl/wiki/plugins/viewsource/viewpagesrc.action?pageId=174457578)
- Minimum allocation units: GPU nodes are charged in **1/4-node increments** (1 GPU + 1/4 cores + 1/4 memory each); you cannot buy fewer than 1/4 node on gpu_a100/gpu_h100 (1/8 node = 1 MIG slice on gpu_mig). CPU nodes are charged in **1/8-node increments** — [Shared usage accounting](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974114/Shared+usage+accounting)
- Partial-node rounding rule: "any combination of memory and/or cores (or GPUs) will be rounded up to the next eighth node (quarter for the GPU nodes)... The resource (memory/cores) that is requested at the highest fraction will define the resource allocation". Requesting 1/4 memory + 1/2 cores ⇒ charged 1/2 node. cgroups enforce the requested CPU/memory as the actual limit — [Shared usage accounting](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974114/Shared+usage+accounting)
- Billing duration: regular jobs are billed for **actual run time** (1-second resolution), not requested walltime; jobs cancelled before start consume 0 SBUs; reservations are billed in full. "You will be charged for all cores in the node(s) that you reserved, regardless of the actual number of cores used" — [Shared usage accounting](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974114/Shared+usage+accounting)
- Compute SBUs from `sacct` yourself: SBUs ≈ `billing` field in `AllocTRES` × elapsed hours (worked example: 128 × 87/3600 = 3.1 SBU); jobs in reservations are not charged — [Source](https://servicedesk.surf.nl/wiki/plugins/viewsource/viewpagesrc.action?pageId=174457578)
- Monitor budget with `accinfo` / `accuse` (`accinfo --product=cpu`, `accinfo --product=gpu`); the central accounting server updates ~once per 24 h, use `budget-overview` for fresher data — [Source](https://servicedesk.surf.nl/wiki/plugins/viewsource/viewpagesrc.action?pageId=174457578)
- **Money:** SURF Services and Rates 2026: Snellius "Tariff per 1,000 SBU: 17 euro; RCCS tariff per CPU- or GPU-SBU: 0.75 credits; Project space 12 euro/TB/month (RCCS 500 credits/TB/month)". All rates excl. VAT — [SURF Services and rates 2026 PDF (issued Aug 2025; update 1 Feb 2026)](https://www.surf.nl/files/2025-12/surf_diensten-en-tarieven-2026_web_v4.pdf); English version of the same brochure — [PDF](https://www.surf.nl/files/2025-10/sf_diensten26_en_web_v2.pdf)
- SURF's own SBU planning tool: the Snellius resource calculator (no login; exports JSON/Excel) — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/282133297/How+to+use+the+Snellius+resource+calculator)
- SURF notes Snellius "is a machine designed for large compute jobs. We encourage users to develop workflows that schedule jobs running on at least a full node of a particular type" — [Shared usage accounting](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974114/Shared+usage+accounting)

### Inferences (worked examples, computed from the cited rates — labelled as computation, not platform statements)
- Distillation run of 50 GPU-hours on 1× A100 = 50 × 128 = 6,400 SBU ≈ €109 institutional; on 1× H100 = 9,600 SBU ≈ €163; each CPU-only benchmark sweep of 100 core-hours on genoa = 100 SBU ≈ €1.70.
- A full H100 node for clean exclusive timing costs 768 SBU/h (4 × 192); a full A100 node 512 SBU/h — 4× the per-GPU rate, so only do whole-node timing when sharing would invalidate results.
- A realistic request for this project (say 100–200 GPU-hours + CPU preprocessing + buffer) is ≈ 25k–50k SBU, consistent with VU's advice to start at 50,000 SBUs (see §3).

### Gaps
- The wiki pages do not display modification dates; the €17/1,000 SBU rate is from the published 2026 brochure (updates noted 1 Feb / March 2026) and could change in the 2027 edition.
- No public per-partition "minimum spend" or per-job minimum billing time was found (the smallest allocation is the de-facto minimum).

---

## 3. Access routes for a UvA MSc student / supervisor

### Takeaway
UvA has a direct (RCCS-type) contract with SURF: any UvA member — including MSc students — can request a Snellius account and SBUs through the SURF servicedesk web form ("Direct institute contract"), which routes through the UvA ICT coordinator for approval. Alternatives: an NWO Small Compute application (≤1,000,000 SBU, needs a tenured/tenure-track main applicant, 1–2 week turnaround) or a course/education account arranged by the course organiser (as UvA's Deep Learning course does).

### Cited findings
- Access options on SURF's "Obtaining an account on Snellius": (1) NWO applications (large multi-year projects, or smaller/pilot projects up to 1 year), (2) institute direct contracts (RCCS) for small-to-medium quantities, (3) **"UvA, VU, PCG, TU/e, EUR: Members can request access via the form"** (SURF servicedesk form), plus a promising-application support programme — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660190/Obtaining+an+account+on+Snellius)
- SURF's "Access for researchers through a direct contract" page lists **UvA** among institutions with a contract: "Submit your request for the required capacity via the SURF service desk (web form 'Direct institute contract'). Your request will be sent directly to your institution's ICT coordinator. If he approves the request, SURF will be notified and the account will be set up for you." Same form covers extra project space/storage — [Source](https://www.surf.nl/en/access-to-computing-and-storage-capacity-via-direct-contract); the wiki version notes access "can be provided through direct access for members of UvA, VU and TUE... requires the approval of the corresponding IT departments" — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660197/Institute+s+direct+contracts)
- A UvA lab guide (MultiX, UvA Informatics Institute) documents the practical student route: log into the SURF servicedesk portal with **UvA credentials**, click "Direct institute contract", choose UvA as organisation, tick `Snellius CPU` / `Snellius GPU` / `Snellius project space`, give an SBU estimate, describe the thesis project and supervisor ("You do not need to include the project leader's information") — [Source (page dated Mar 18, 2025)](https://multix.io/multix-docs/cluster.html)
- NWO Small Compute (via SURF): up to and including **1,000,000 CPU or GPU SBU** of Snellius cluster computing, incl. max 200 GB directory storage, 4 hours support, optionally 50 TB tape / 10 TB project space; applications open continuously; **one application per service type per calendar year**; "Within 1 to 2 weeks after submitting your application, you can have access" — [Source](https://www.surf.nl/en/small-compute-applications-nwo)
- PI eligibility for Small Compute: the main applicant must hold a **tenured or tenure-track appointment** (or a temporary appointment that lasts at least the project duration, with the organisation guaranteeing completion); zero-hours contracts excluded; students cannot be main applicants — [Source](https://www.surf.nl/en/small-compute-applications-nwo). The 2026 call re-opened with a data-management-plan change (DMP now assessed with the proposal) — [SURF news, 4 Feb 2026](https://www.surf.nl/en/news/good-to-know-for-researchers-you-can-once-again-apply-for-computing-time-via-nwo-and-surf)
- Typical direct-contract sizes (VU analogue, UvA's numbers not published): a VU researcher **or master student** can request up to 500,000 CPU and/or 300,000 GPU SBUs per person per year; VU recommends starting with the default 50,000 SBU and requesting a top-up later; costs are billed to faculties (no direct researcher cost) — [VU Research Support Handbook, page dated July 6, 2026](https://rdm.vu.nl/tools/snellius/cost_access.html)
- Education route: the UvA Deep Learning course gives **every student a Snellius account** (partition `gpu_mig`, plus `gpu_a100`) — proof that course accounts exist and are arranged institutionally — [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html)
- GPU access is **not granted by default** even with an account: GPU nodes require explicit GPU access in the proposal/request (NWO grantees who did not request GPUs have no GPU access) — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660253/Remote+visualization+desktop+on+Snellius); the int3 dev node likewise requires "access to the gpu partition and at least 1 SBU of GPU budget" — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/74225195/Interactive+development+GPU+node)
- Practicalities of getting on the system: accept the Usage Agreement at portal.cua.surf.nl; SSH only from whitelisted IP ranges (via UvA network/VPN); doornode for travel (`ssh user@doornode.hpcv.surf.nl`); 24-h ban after 5 failed logins — [Snellius FAQ](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660265/Snellius+FAQ), [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html)

### Inferences
- For this thesis project: the fastest route is the UvA direct-contract form (student or supervisor submits; UvA ICT coordinator approves; request GPU SBUs explicitly). The supervisor route via Small Compute is only needed above ~1M SBU or if UvA's internal contract has per-person caps similar to VU's (500k CPU / 300k GPU per person per year).
- Because GPU access must be requested explicitly, tick `Snellius GPU` in the form or the account will be CPU-only.

### Gaps
- UvA-specific SBU caps and the average approval turnaround under the direct contract are not published anywhere I could find (VU's 500k/300k and 50k-default are the closest analogue). Ask the UvA ICT coordinator or SURF servicedesk for current UvA pool sizes.
- I found no public SURF page describing how course/education accounts are provisioned (the DL course shows they exist; the mechanism — presumably the organiser requests a course reservation via servicedesk — is undocumented publicly).

---

## 4. Job limits, walltime, queues, Slurm specifics

### Takeaway
Max walltime is 120 h on every partition except `gpu_vis` (24 h). Jobs ≤1 h land on dedicated short-job nodes with much shorter waits. Single-node jobs are sharable by default (up to 8 per CPU node / 4 per GPU node); `--exclusive` gives a clean node. Job arrays are supported; per-user job-count limits exist per account/QOS but are not published platform-wide.

### Cited findings
- Walltime: "the walltime... is 120 hours for all partitions. One exception is the gpu_vis partition, where the maximum walltime is 24 hours" — [Snellius partitions](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions); Slurm docs page restates 120 h for CPU and GPU queues — [SLURM batch system](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660221/SLURM+batch+system)
- Short jobs: "Whenever you submit a job that uses at most 1 hour walltime to the 'thin', 'fat' or 'gpu' partitions, SLURM will schedule the job on a node that is only available for such short jobs. This effectively reduces the wait time" (but the short-job node pool is small, so huge short jobs won't fit) — [Snellius partitions](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions) — ideal for 20–60 min benchmark jobs.
- Choose walltime generously (SURF recommends 1.5–2× expected runtime; shorter walltimes are slightly easier for the scheduler to backfill); overrun = job killed; billing is for actual runtime — [SLURM batch system](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660221/SLURM+batch+system)
- Queue predictability: SURF says waiting times on regular GPU partitions "can be long and unpredictable" (statement made to justify gpu_vis for interactive work) — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660253/Remote+visualization+desktop+on+Snellius)
- Shared-node limits from Slurm itself: "Single-node jobs run on a shared node by default. Add --exclusive if you want to use a node exclusively. A full node consists of 128 CPU cores, 229376 MiB of memory and 0 GPUs and can be shared by up to 8 jobs" (rome); "By default shared jobs get 1792 MiB of memory per CPU core, unless explicitly overridden with --mem-per-cpu, --mem-per-gpu or --mem" — [Interactive jobs](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660230/Interactive+jobs), same message under salloc — [PyCharm remote dev page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30668881/PyCharm+and+other+JetBrains+IDEs+for+remote+development)
- GPU job scripts: `#SBATCH --partition=gpu_h100` (or gpu_a100), `--nodes=1`, `--ntasks=1`, `--gpus-per-node=1..4`, `--cpus-per-task=16`, `--mem=180G`, `--time=...` with `srun apptainer exec --nv ...` — [LLM inference with vLLM tutorial](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/232851290/LLM+inference+on+Snellius+with+vLLM); course-style example uses `#SBATCH --partition=gpu_mig --gpus=1 --cpus-per-task=9` — [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html); SURF's example scripts show `--ntasks`, `--cpus-per-task`, `--partition=rome` patterns — [Example job scripts](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660234/Example+job+scripts)
- Interactive allocation: `salloc --gpus=1 --partition=gpu_a100 --time=01:00:00`, then `ssh gcn<NN>` (use tmux; session dies with the SSH connection); interactive jobs billed only for actual session time — [ML Notebooks guide](https://fkariminejadasl.github.io/ml-notebooks/gpu/), [Interactive jobs](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660230/Interactive+jobs)
- Job arrays: supported — `#SBATCH --array=1-16%8` starts 16 sub-jobs, ≤8 in parallel; `%N` throttles your own footprint (UvA DL course context) — [Source](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html)
- `squeue` pending reasons: `Priority`, `QOSResourceLimit` (job exceeds per-account limits), `Resources`; estimated start via `scontrol show job <ID>` (worst-case) — [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html); node info via `sinfo` — [SLURM batch system](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660221/SLURM+batch+system)
- Staging/service partitions: "only 1/4 node per job is allowed on the staging partition" — [Transfer files page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/92668162/Transfer+files+between+systems+or+directories)
- Course-account example of per-user limits (not platform-wide): DL-course student accounts are capped at 2 simultaneously running jobs, max 4 GPUs / 72 cores / 480 GB per job — [Source](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html)
- Login-node discipline: any login-node command running longer than ~15 minutes is killed; GPU/long work must go through Slurm — [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html), [SURF-ML agent guide](https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md)
- Web alternative: Open OnDemand at https://ondemand.snellius.surf.nl/ (file manager, job templates, interactive Jupyter/RStudio) — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/101089402/Web-based+access+to+Snellius+Open+OnDemand)

### Inferences
- For a sweep of many small GPU jobs, combine job arrays with the `%` concurrency cap and ≤1 h walltime (short-job nodes) — this maximises backfill chances and minimises queue time.
- Because billing covers only actual runtime, set walltimes generously (2×) without budget penalty; the only cost of a long walltime is (slightly) worse scheduling.

### Gaps
- **Typical queue times for gpu_a100/gpu_h100 are not documented numerically** anywhere public; SURF only qualifies them as "long and unpredictable" at times. Plan empirically (submit short benchmark jobs and observe); `sinfo`/`squeue` on the live system gives current demand.
- **Platform-wide per-user max-jobs / max-submit limits for regular accounts are not published** (Slurm QOS/association limits exist — the DL-course caps prove the mechanism — but numbers for standard NWO/direct-contract accounts are unknown). The UvA student numbers above are course-specific.

---

## 5. Software stack (modules, Python, PyTorch/CUDA, containers, ONNX Runtime)

### Takeaway
Snellius uses yearly EasyBuild module stacks selected by meta-modules (`2022`, `2023`, `2024`, `2025`), foss/GCC-based, ~400 packages per year, with PyTorch and CUDA modules available (e.g. PyTorch 2.1.2–CUDA-12.1.1 on 2023a; 2.x–CUDA 12.6/12.8–12.9 on 2024a/2025a/b). User-managed Python environments with venv+pip or conda (Anaconda3/2025.06-1, Miniconda3 modules) are standard practice and allowed. Apptainer is the only container runtime (Docker unsupported). ONNX Runtime GPU has no documented module — install it via pip in your own environment or a container.

### Cited findings
- Yearly software stacks via meta-modules: `module load 2024` (or 2023/2025) then load packages; SURF updates the stack once per year (~400 packages); rules: versioned software, official release within 2 years, max 2 versions per package per year; fresh stacks get full support, older ones deprecate — [SURF software policy page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660267/Software+policy+Snellius) summarised in [SURF EUM25 slides (Mar 2025)](https://users.ugent.be/~kehoste/eum25/021_eum25_site_talk_SURF.pdf); `module avail` first requires loading a meta-module — [ML Notebooks](https://fkariminejadasl.github.io/ml-notebooks/gpu/)
- Example module sets: `module load 2024; module load CMake/3.29.3-GCCcore-13.3.0; module load CUDA/12.6.0; module load Python/3.12.3-GCCcore-13.3.0` — [MicroHH docs (tested on Snellius)](https://microhh.readthedocs.io/en/latest/computing_systems/snellius.html); `module load 2023; module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1` — [public student repo](https://github.com/lorypota/snellius-final-assignment)
- PyTorch module availability by toolchain (EasyBuild supported-software table): 2.1.2-CUDA-12.1.1 (foss 2023a), 2.3.0-CUDA-12.4.0 (2023b), 2.6.0 / 2.7.1-CUDA-12.6.0 (2024a), 2.9.1-CUDA-12.8.0 (2025a), 2.9.1-CUDA-12.9.1 (2025b), one `-whl` variant per release — [EasyBuild PyTorch page](https://docs.easybuild.io/version-specific/supported-software/p/PyTorch/)
- Python modules by stack: `Python/3.12.3-GCCcore-13.3.0` (2024), `Python/3.13.1-GCCcore-14.2.0` (2025) — [MicroHH docs](https://microhh.readthedocs.io/en/latest/computing_systems/snellius.html), [ML Notebooks](https://fkariminejadasl.github.io/ml-notebooks/gpu/)
- Conda allowed: `module load 2025; module load Anaconda3/2025.06-1` (warning about mixing conda+modules can be ignored if you only load those two per the UvA course; install via `conda env create` inside a Slurm job because installs take 20–30 min and login-node commands are killed at 15 min) — [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html); Miniconda3/25.5.1-1 also present — [ML Notebooks](https://fkariminejadasl.github.io/ml-notebooks/gpu/)
- venv + pip allowed and common: `module load Python/3.13.1-GCCcore-14.2.0; python -m venv venv_name; source venv_name/bin/activate; pip install ...` (GPU wheel of torch installs by default, e.g. 2.8.0+cu128) — [ML Notebooks](https://fkariminejadasl.github.io/ml-notebooks/gpu/); AMUSE install guide shows the same venv/pip workflow on Snellius — [Source](https://amuse.readthedocs.io/en/latest/install/howto-install-AMUSE.html)
- Containers: **"On Snellius only Apptainer is installed"** (symlink `singularity` → `apptainer`); Docker is not supported on Snellius ("Docker is not supported by Snellius, we will utilize Apptainer") — [Apptainer page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660251/Apptainer+formerly+Singularity), [vLLM tutorial](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/232851290/LLM+inference+on+Snellius+with+vLLM). Build/pull containers in a Slurm job (e.g. on rome/staging), not on login nodes; run with `apptainer exec --nv` (binds host NVIDIA driver) — [SURF-ML agent guide](https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md), [Apptainer GPU docs](https://apptainer.org/docs/user/main/gpu.html)
- Prebuilt shared containers: NVIDIA NGC-based vLLM container at `/projects/2/managed_datasets/containers/vllm/vllm.sif` (torch 2.9.0a, vllm 0.10.1.1, CUDA 13.0, transformers 4.55.2, flash_attn, wandb, datasets 4.3.0) plus a leaner `cuda-13.0-vllm.sif`; SBUs for a 1×-GPU job example `--partition=gpu_a100 --gpus-per-node=1 --time=02:00:00` — [vLLM tutorial](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/232851290/LLM+inference+on+Snellius+with+vLLM)
- EasyBuild local installs: `module load eb/<latest>; eb -S <name>; eblocalinstall <easyconfig>` for software missing from the stack — [EasyBuild tutorial](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660248/EasyBuild+tutorial)
- OS: RHEL on compute nodes (TOP500 lists RHEL 9.2 for the H100 partition) — [Source](https://www.top500.org/system/180316/); NVIDIA driver on GPU nodes kept up to date uniformly, which can break apps expecting older drivers — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/1474750/Visualization+software+and+hardware+in+Snellius)

### Inferences
- Recommended environment for this project: `module load 2025` + a Python module or Anaconda3 module + your own venv with `pip install torch transformers datasets onnxruntime-gpu`; alternatively a container built on `rome`/`staging` from CUDA NGC if you need exact library control for ONNX/ORT versions.
- ONNX Runtime GPU feasibility: since pip-installing packages in venvs is standard and compute nodes expose the NVIDIA driver, `pip install onnxruntime-gpu` should work if its CUDA/cuDNN requirements match the loaded modules or the PyTorch-bundled wheels (ORT ≥1.19 defaults to CUDA 12.x; since 1.27 PyPI builds use CUDA 13.0; cuDNN major version must match — [ONNX Runtime CUDA EP docs](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)). This is an inference, not a SURF-documented fact.

### Gaps
- **No documented `onnxruntime` module or SURF ONNX tutorial exists** (searched the SKB and web); treat pip/container installation as the route and verify on the int3/GPU node.
- **uv is not mentioned in any SURF document I found.** Nothing suggests it is prohibited (pip/venv/conda are explicitly used; uv is a user-space static binary on many HPC systems), but there is no official guidance → if used, install to `$HOME`/project space and verify; otherwise stick to venv+pip or conda to stay on the documented path.
- Exact 2025-stack module names (e.g. latest PyTorch module) should be confirmed with `module avail` after `module load 2025` on the live system.

---

## 6. Storage, quotas, purge, and internet/Hugging Face access

### Takeaway
Home: 200 GiB, 1M files, nightly backup. Scratch: 8 TiB combined (scratch-local purges at 6 days, scratch-shared at 14 days, no backup, no warning). Node-local NVMe (`/scratch-node` via `--constraint=scratch-node`) is wiped at job end — best for I/O-heavy training. SURF's ML team states compute nodes have open internet ingress/egress and recommends heavy transfers via `staging` jobs; HF checkpoints go to scratch-shared; SURF also hosts pre-downloaded datasets/models and a shared HF cache.

### Cited findings
- Filesystem table (quotas/purge/backup) — [Snellius filesystems](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius+filesystems):
| Filesystem | Quota | Files quota | Mount | Expiration | Backup |
|---|---|---|---|---|---|
| Home | 200 GiB | 1,000,000 | /home | 15 weeks after project end | Nightly incremental (3-week retention of deleted files) |
| Scratch-local | 8 TiB combined (all scratch) | 3,000,000 soft | /scratch-local | files unchanged 6 days auto-deleted | none |
| Scratch-shared | (same 8 TiB pool) | (same) | /scratch-shared | files unchanged 14 days auto-deleted | none |
| Scratch-node (NVMe; only nodes with the scratch-node constraint) | none | none | /scratch-node | **deleted when the job ends** | none |
| Project | per request | per request | /projects/<name> | project end (+4-week grace) | none |
| Archive | per request | per request | /archive (login/staging nodes only) | project duration | nightly |
- "You will not receive a notification prior to automatic deletion!" and purge applies at file level; quota errors are often **inode** (many small files), not bytes — [Snellius filesystems](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius+filesystems), orphan-scratch cleanup doc — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/112591214/Cleaning+up+orphan+scratch+directories). Check usage with `myquota` — [Source](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/112591214/Cleaning+up+orphan+scratch+directories)
- `$TMPDIR` points to `/scratch-local/<node-view>` by default; **only** with `--constraint=scratch-node` does `$TMPDIR` point at the node-local NVMe; when requesting part of a shared node you also get only part (25/50/75%) of the NVMe — [Snellius filesystems](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius+filesystems)
- `/scratch-local` is *not* physically local (all views live on one GPFS; visible from all nodes via canonical path) — [Snellius filesystems](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius+filesystems)
- Run simulation I/O from scratch, not home (parallel GPFS vs. "moderate, normal" home); SURF says "run all your simulations from the shared scratch space" — [Small Compute applications page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660193/Small+Compute+applications)
- **Internet/network:** login and compute nodes "allow both inbound and outbound network connections (open ingress and egress)"; bulk transfers and many-small-file transfers should run as `staging` jobs — [SURF-ML agent guide (SURF's ML team, referencing SURF docs of 2026-09-10)](https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md). Counter-point from a third-party eval harness that supports Snellius: "Compute nodes typically have no internet access, so all assets must be pre-downloaded" (generic warning for HPC clusters incl. Snellius) — [OpenEuroLLM oellm-eval](https://github.com/OpenEuroLLM/oellm-eval). The UvA DL course routinely has students download datasets (e.g. CIFAR-10) directly **inside job scripts to `$TMPDIR`** — [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html)
- Data transfer mechanics: rsync **must not** run on interactive nodes — use `srun -p staging rsync -avzP --checksum --append-verify ...` or a staging sbatch job; rclone is preinstalled on login nodes; archive/Globus/GridFTP options exist — [Transfer files page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/92668162/Transfer+files+between+systems+or+directories), [Data Archive from Snellius](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/62227267/Data+Archive+Accessing+from+Snellius)
- Hosted datasets/models: `/scratch-nvme/ml-datasets/` and `/projects/2/managed_datasets/`, incl. a shared HF cache (`cache_dir="/projects/2/managed_datasets/hf_cache_dir"`, `local_files_only=True`); request missing datasets via servicedesk to avoid duplicate downloads; restricted datasets need an access screenshot ticket — [Available datasets and models on Snellius](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/62227640/Available+datasets+and+models+on+Snellius)
- HF-on-Snellius pattern from SURF-ML: fetch HF models to a scratch-shared cache; set `HF_HOME=/scratch-shared/$USER/hf`, use the shared cache with `HF_HUB_OFFLINE=1` for vLLM — [Available datasets page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/62227640/Available+datasets+and+models+on+Snellius), [SURF-ML agent guide](https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md)
- Large downloads of HF data into project space via `git lfs`/git clone are used in national projects (GPT-NL pipeline: "From Hugging Face using git, allowing version-controlled synchronization of datasets") — [TNO GPT-NL architecture doc, Jan 2025](https://resolver.tno.nl/uuid:9b9afee3-3cd1-44e7-95d7-03964f1b3520)

### Inferences (recommended HF download strategy, synthesised from the above)
- Treat compute-node internet as *available but not guaranteed* (SURF-ML says open egress; OpenEuroLLM assumes none). Safest portable workflow: pre-download datasets/models **once** (a `staging` or short CPU job, or the shared HF cache if present), keep them in `/scratch-shared/$USER/hf`, and run all training/benchmark jobs with `HF_HOME` pointing there and `HF_HUB_OFFLINE=1`. This also avoids re-downloading with every array task.
- For the segmenter distillation: multilingual datasets (likely GBs, many small files) should be repacked (HDF5/ZIP/webdataset-style) into scratch-shared to respect the 3M-inode soft limit and the 14-day purge (touch/refresh or re-download if a long project).

### Gaps
- I found **no primary SURF statement in the public docs that explicitly promises compute-node internet access**; the open-egress claim is from SURF's own ML-team GitHub guide (reliable but secondary) and contradicted by third-party guidance. Test with a 1-minute job (`curl -sI https://huggingface.co`) before designing the pipeline around it.
- Exact bandwidth from Snellius to the internet/HF CDN is not documented.

---

## 7. SURF best practices for many-small-GPU jobs, data loading, and benchmarking

### Takeaway
SURF's guidance for GPU throughput: copy input data to scratch/`$TMPDIR` before compute and copy results back; pack small files into HDF5/ZIP/TAR (never thousands of loose image/text shards on GPFS); raise dataloader `num_workers` (≥8); pack multiple program instances into one allocation (you are billed for reserved cores regardless of use); use ≤1-h short-job nodes for tests; use job arrays for sweeps; use `--exclusive` when clean node state is required. For inference throughput, SURF's vLLM tutorial shows the persistent-server + async-requests pattern.

### Cited findings
- Copy-in/copy-out pattern: `$TMPDIR` for temporary job data (not `/tmp`); copy inputs from slow home to scratch before running, copy outputs back before the job ends — [Writing a job script](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660220/Writing+a+job+script), [SurfML agent guide](https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md), UvA DL tutorial makes scratch mandatory for datasets like CIFAR-10 in course jobs and suggests downloading straight to scratch — [Source](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html)
- Concurrent small programs in one job (SURF example scripts): loop `srun --ntasks=1 --cpus-per-task=1 prog &` over `$SLURMM_NTASKS` and `wait`, then copy outputs back — makes full use of the reserved (and billed) cores — [Example job scripts](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660234/Example+job+scripts); "You will be charged for all cores in the node(s) that you reserved, regardless of the actual number of cores used... it makes sense to write a job script that runs multiple instances of this application in parallel" — [Shared usage accounting](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974114/Shared+usage+accounting)
- Data formats (SURF deep-learning data tutorial): individual files only for <1 GB / <1,000-sample datasets; HDF5 for array-like data (consistent, fast); LMDB only for >100 GB and >4 KB items; ZIP/TAR scale well (cache TAR member names); PyTorch default `num_workers=0` — set ≥8; encoding images can slow reads up to 5× on FFHQ; GPFS block size 4 kB drives the small-file penalty — [Best Practice for Data Formats in Deep Learning](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/56295498/Best+Practice+for+Data+Formats+in+Deep+Learning)
- Short-job nodes: ≤1-h jobs to thin/fat/gpu partitions get dedicated fast-turnaround nodes — good "for testing the setup and correctness of your jobs before submitting long-running production runs" — [Snellius partitions](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions)
- Sweeps: job arrays with `%` concurrency cap (e.g. `--array=1-16%8`) to avoid blocking the cluster — [UvA DL tutorial](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html)
- Inference/service efficiency (SURF pattern): start one vLLM server in the job (model loaded once), then drive it with an async client with a concurrency semaphore ("achieve much higher throughput than sequential requests, fully utilizing the GPU and your budget") — [vLLM tutorial](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/232851290/LLM+inference+on+Snellius+with+vLLM); multi-node DDP via `torchrun` through Apptainer — [SURF-ML AI Guide](https://github.com/SURF-ML/Snellius-AI-Guide/blob/main/05-multi-nodes-torchrun/README.md)
- Node hygiene for development: sanity-check GPU code on the `int3` MIG node (15-min limit) before spending SBUs; check `hostname` — login nodes are for editing/submitting only — [Interactive development GPU node](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/74225195/Interactive+development+GPU+node), [SURF-ML agent guide](https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md)
- OMP threading: `export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"` in GPU job examples — [SURF-ML agent guide](https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md)
- Quota-crossing gotcha for many-small-jobs: job outputs left in node-specific scratch dirs become invisible "orphan" data that still counts against your quota; clean with a `cbuild` job running `find /gpfs/scratch1/nodespecific/ -maxdepth 2 -type d -user <login> -exec rm -rf {} \;` (≈1 SBU) — [Cleaning up orphan scratch directories](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/112591214/Cleaning+up+orphan+scratch+directories)

### Inferences (benchmarking plan for this project, derived from the cited rules)
- For clean CPU/GPU segmenter timings: request a whole GPU node `--exclusive` (or a full fat/thin node CPU-only for CPU-mode timing), stage the eval corpus into `$TMPDIR` (NVMe via `--constraint=scratch-node` if disk-bound), pin `OMP_NUM_THREADS`/`num_workers`, and report SURF's published A100/H100 bandwidths as hardware context. Use the ≤1-h short-job nodes for the many short timing runs; use arrays for corpus/sweep variants.
- Budget-safety habits that follow directly from the billing rules: exit early on failure (billed only for actual runtime), never submit oversized interactive allocations (full charge even when idle — [PyCharm page](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30668881/PyCharm+and+other+JetBrains+IDEs+for+remote+development)), and remember a 1-GPU job on gpu_a100/gpu_h100 always drags 1/4 of the node's cores and RAM billing (18 cores on A100, 16 on H100).

### Gaps
- SURF publishes no dedicated "clean benchmarking on Snellius" guide (no guidance on CPU frequency pinning, NUMA affinity, or run-to-run variance); the `--exclusive` flag, short-job nodes, and published GPU bandwidths are the only documented hooks.
- No documented cgroup/enforcement details for GPU memory oversubscription on shared GPU nodes (beyond the general cgroup statement for CPU/memory).

---

## Source index (all URLs referenced above)

**SURF User Knowledge Base (servicedesk.surf.nl wiki — live pages, undated; accessed 26 Nov 2026):**
- Snellius partitions: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660209/Snellius+partitions
- Snellius hardware: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660208/Snellius+hardware
- Snellius accounting: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974104/Snellius+accounting
- Shared usage accounting: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/300974114/Shared+usage+accounting
- Old partitions/accounting page revision (SBU worked examples; superseded page, use only for examples): https://servicedesk.surf.nl/wiki/plugins/viewsource/viewpagesrc.action?pageId=174457578
- Resource calculator how-to: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/282133297/How+to+use+the+Snellius+resource+calculator
- Obtaining an account: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660190/Obtaining+an+account+on+Snellius
- Institute's direct contracts: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660197/Institute+s+direct+contracts
- Small Compute applications (wiki): https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660193/Small+Compute+applications
- SLURM batch system: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660221/SLURM+batch+system
- Writing a job script: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660220/Writing+a+job+script
- Example job scripts: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660234/Example+job+scripts
- Interactive jobs: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660230/Interactive+jobs
- PyCharm/remote dev (salloc output): https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30668881/PyCharm+and+other+JetBrains+IDEs+for+remote+development
- Interactive development GPU node (int3): https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/74225195/Interactive+development+GPU+node
- Snellius FAQ (login/whitelist/doornode): https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660265/Snellius+FAQ
- Connecting to the system: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660216/Connecting+to+the+system
- Open OnDemand: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/101089402/Web-based+access+to+Snellius+Open+OnDemand
- Snellius filesystems: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius+filesystems
- Cleaning up orphan scratch directories: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/112591214/Cleaning+up+orphan+scratch+directories
- Transfer files between systems: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/92668162/Transfer+files+between+systems+or+directories
- Data Archive from Snellius: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/62227267/Data+Archive+Accessing+from+Snellius
- Software policy Snellius: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660267/Software+policy+Snellius
- EasyBuild tutorial: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660248/EasyBuild+tutorial
- Apptainer page: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660251/Apptainer+formerly+Singularity
- LLM inference on Snellius with vLLM: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/232851290/LLM+inference+on+Snellius+with+vLLM
- Available datasets and models on Snellius: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/62227640/Available+datasets+and+models+on+Snellius
- Best Practice for Data Formats in Deep Learning: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/56295498/Best+Practice+for+Data+Formats+in+Deep+Learning
- Remote visualization / gpu_vis: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660253/Remote+visualization+desktop+on+Snellius
- Visualization software and hardware: https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/1474750/Visualization+software+and+hardware+in+Snellius

**surf.nl (official service and call pages):**
- Small Compute applications (NWO): https://www.surf.nl/en/small-compute-applications-nwo
- Direct purchase computing services (contract types): https://www.surf.nl/en/direct-access-to-compute-services
- Access for researchers via direct contract (lists UvA): https://www.surf.nl/en/access-to-computing-and-storage-capacity-via-direct-contract
- HPC facilities at universities: https://www.surf.nl/en/high-performance-compute-facilities-at-universities
- 2026 computing-time call news (4 Feb 2026): https://www.surf.nl/en/news/good-to-know-for-researchers-you-can-once-again-apply-for-computing-time-via-nwo-and-surf
- Snellius service page: https://www.surf.nl/en/services/compute/snellius-the-national-supercomputer
- GPU expansion news (11 July 2024): https://www.surf.nl/en/news/gpu-expansion-of-supercomputer-snellius-enables-even-faster-data-processing-for-dutch
- SURF Services and Rates 2026 (Dutch, updated 1 Feb 2026): https://www.surf.nl/files/2025-12/surf_diensten-en-tarieven-2026_web_v4.pdf ; (English, Aug 2025 issue): https://www.surf.nl/files/2025-10/sf_diensten26_en_web_v2.pdf ; March 2026 update: https://www.surf.nl/files/2026-03/surf-diensten-en-tarieven-2026_update-maart.pdf

**UvA / VU / community sources (secondary, dated):**
- UvA Deep Learning course tutorial (Guide 1, Snellius; 2025 course edition): https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial1/Lisa_Cluster.html
- MultiX Lab (UvA) cluster guide, Mar 18 2025: https://multix.io/multix-docs/cluster.html
- VU Research Support Handbook Snellius cost/access, July 6 2026: https://rdm.vu.nl/tools/snellius/cost_access.html
- SURF-ML/snellius-agent-guide (SURF ML team; partitions data as of 2026-09-10): https://github.com/SURF-ML/snellius-agent-guide/blob/main/snellius.md
- SURF-ML/Snellius-AI-Guide (torchrun): https://github.com/SURF-ML/Snellius-AI-Guide/blob/main/05-multi-nodes-torchrun/README.md
- SURF-ML/vllm-inference-slurm: https://github.com/SURF-ML/vllm-inference-slurm
- SURF EUM25 slides (EasyBuild/software policy, Mar 2025): https://users.ugent.be/~kehoste/eum25/021_eum25_site_talk_SURF.pdf
- ML Notebooks GPU guide: https://fkariminejadasl.github.io/ml-notebooks/gpu/
- MicroHH Snellius docs (module example): https://microhh.readthedocs.io/en/latest/computing_systems/snellius.html
- EasyBuild supported PyTorch versions: https://docs.easybuild.io/version-specific/supported-software/p/PyTorch/
- Apptainer GPU support: https://apptainer.org/docs/user/main/gpu.html
- ONNX Runtime CUDA Execution Provider: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- TOP500 Snellius Phase 3 GPU: https://www.top500.org/system/180316/
- OpenEuroLLM oellm-eval (compute-node internet warning): https://github.com/OpenEuroLLM/oellm-eval
- TNO GPT-NL data curation pipeline (HF via git-lfs into Snellius, Jan 2025): https://resolver.tno.nl/uuid:9b9afee3-3cd1-44e7-95d7-03964f1b3520
