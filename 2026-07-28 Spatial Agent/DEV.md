# DEV.md

Internal developer notes for SpatialAgent. This is not user-facing documentation —
it records *why* certain non-obvious changes exist so they don't get silently
reverted or re-broken.

## Preventing Jupyter kernel crashes on macOS

Running `main.ipynb` against real spatial datasets (e.g. Xenium) caused repeated,
unexplained kernel deaths ("kernel died, restarting", no Python traceback). Root
cause analysis found **three independent failure modes** that all manifest
identically to the user (a dead kernel with no traceback):

- **Root cause 3 (the one that recurred until the end) is a data bug** — a malformed
  sparse `X` in the input `.h5ad` whose column indices exceed `n_vars`, making
  `scipy` read out of bounds and segfault during `sc.pp.filter_genes`. Fixed with a
  validation/repair guard so bad data can never again crash the kernel. This is what
  was still crashing after the environment was fixed.
- **Root cause 2 is an environment/packaging problem** — duplicate native `libomp`
  runtimes from pip-bundled wheels — fixed by building the scientific core from
  conda-forge. This fixed the *original* hard crashes.
- **Root cause 1** (unbounded REPL memory + missing thread caps) is a set of
  code-level mitigations that reduce a slower class of kernel death and harden
  against thread oversubscription. Defense-in-depth.

The three are unrelated and each had to be fixed separately; fixing one just exposed
the next. Two diagnostic notes worth reading before re-treading this ground:
- Root cause 2's "false lead" note — an earlier pass mis-diagnosed the crash as an
  HDF5 version problem (`h5py>=3.13`) and that "fix" did **not** hold.
- Root cause 3 was found only after adding `faulthandler` (Root cause 3 section):
  the first crash report pointed at the garbage collector, which was a red herring;
  the faulthandler traceback named the real culprit (`scipy` sparse indexing).

This section is written so an LLM (or a developer) starting from a **clean
checkout of the original, unpatched codebase** can apply the same fixes
mechanically, without needing to re-run the diagnosis. Each step below names the
exact file, the exact anchor text to locate, and the exact change to make.

### Root cause 1: unbounded memory + native thread/library conflicts

`spatialagent/tool/coding.py` executes all LLM-generated analysis code directly
inside the notebook's own kernel process (`exec()`/`eval()` into a persistent
namespace — see `_StatefulPythonREPL`). There is no subprocess isolation. Two
things compound over a long agent session on a large spatial dataset:

- **Memory growth**: the REPL namespace never releases old variables
  (AnnData objects, matrices, matplotlib figures) between tool calls, so memory
  climbs monotonically across a session until the OS OOM-kills the whole
  process. This is silent — Jupyter just reports a dead kernel.
- **Native library conflicts**: this stack loads several independent
  OpenMP/BLAS runtimes in one process (torch, numba, OpenBLAS/MKL via
  numpy/scipy, igraph/leidenalg). On macOS, having more than one of these
  active without thread caps can cause severe thread oversubscription, or an
  outright `OMP Error #15: Initializing libiomp5.dylib, but found libomp.dylib
  already initialized` abort that kills the process instantly.

**Fix — Step 1.** In `spatialagent/__init__.py`, insert the following
immediately after the module docstring and **before** the existing
`from .hooks import (` line (this package is the first thing imported by
`from spatialagent.agent import ...`, so these env vars must be set here to take
effect before numpy/torch/scanpy/numba/leidenalg get imported anywhere,
including later inside the notebook's REPL):

```python
# These must be set before numpy/scipy/torch/numba/scanpy/leidenalg are imported
# anywhere in the process (including by the notebook's execute_python REPL).
#
# Why: this stack links several independent OpenMP/BLAS runtimes (torch, numba,
# OpenBLAS/MKL via numpy-scipy, igraph/leidenalg). When more than one gets loaded
# into the same process on macOS, the result is either severe thread
# oversubscription (many libraries each spawning one thread per core) or an
# outright "OMP Error #15: Initializing libiomp5.dylib, but found libomp.dylib
# already initialized" abort that kills the whole process --  this is what shows
# up in Jupyter as an unexplained "kernel died, restarting" with no Python
# traceback. Capping thread counts and allowing duplicate OpenMP runtimes to
# coexist avoids both failure modes.
import os as _os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    _os.environ.setdefault(_env_var, "4")
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
del _os, _env_var
```

**Fix — Step 2.** In `spatialagent/tool/coding.py`, add imports `gc` and
`resource`, and add `Optional` to the existing `typing` import line. Locate:

```python
import sys
import io
import traceback
import subprocess
import os
import base64
import glob
from contextlib import redirect_stdout, redirect_stderr
from typing import Annotated, Dict, Any, List, Set
from langchain_core.tools import tool
from pydantic import Field
```

Replace with:

```python
import sys
import io
import gc
import resource
import traceback
import subprocess
import os
import base64
import glob
from contextlib import redirect_stdout, redirect_stderr
from typing import Annotated, Dict, Any, List, Set, Optional
from langchain_core.tools import tool
from pydantic import Field

# Warn (rather than let the OS silently OOM-kill the whole kernel process) once
# the REPL's own memory footprint crosses this fraction of total system RAM.
_MEMORY_WARNING_FRACTION = 0.75


def _process_memory_bytes() -> int:
    """Peak resident set size of this process, in bytes (cross-platform)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports it in KiB.
    return peak if sys.platform == "darwin" else peak * 1024


def _total_memory_bytes() -> Optional[int]:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _memory_warning() -> str:
    """Return a warning string if process memory is dangerously high, else ''."""
    total = _total_memory_bytes()
    if not total:
        return ""
    used = _process_memory_bytes()
    frac = used / total
    if frac < _MEMORY_WARNING_FRACTION:
        return ""
    return (
        f"\n[MEMORY WARNING: this process is using ~{used / 1024**3:.1f} GB "
        f"({frac:.0%} of {total / 1024**3:.1f} GB total system RAM). "
        "The kernel may be killed by the OS if this keeps growing. Save any "
        "intermediate results (e.g. adata.write_h5ad(...)) now, and free large "
        "variables (`del big_var`) that are no longer needed before continuing.]"
    )
```

**Fix — Step 3.** In the same file, inside class `_StatefulPythonREPL`, locate
the end of `_get_monitor_paths` (the method immediately before `execute`):

```python
        # Filter to existing directories only
        return [p for p in paths if os.path.isdir(p)]

    def execute(self, code: str) -> Dict[str, Any]:
```

Insert a new method between them:

```python
        # Filter to existing directories only
        return [p for p in paths if os.path.isdir(p)]

    def _cleanup_after_execution(self) -> None:
        """Release memory that tends to accumulate across a long agentic session.

        The REPL namespace is stateful by design (variables persist across
        tool calls), so nothing here touches user variables. It only clears
        cyclic-garbage and any matplotlib figures the executed code left open
        (a very common leak source across many plotting tool calls), since
        those otherwise accumulate for the life of the kernel process.
        """
        plt = self.namespace.get("plt")
        if plt is not None:
            try:
                plt.close("all")
            except Exception:
                pass
        gc.collect()

    def execute(self, code: str) -> Dict[str, Any]:
```

**Fix — Step 4.** In `execute()`, wire the cleanup + memory warning into both
the success and error return paths.

Locate (success path):

```python
            new_images = self._find_new_images(images_before, images_after)
            _new_image_files.extend(new_images)

            return {
                "success": True,
                "output": output + stderr if stderr else output,
                "result": result_str,
                "error": None
            }

        except Exception as e:
```

Replace with:

```python
            new_images = self._find_new_images(images_before, images_after)
            _new_image_files.extend(new_images)

            self._cleanup_after_execution()
            combined_output = (output + stderr if stderr else output) + _memory_warning()

            return {
                "success": True,
                "output": combined_output,
                "result": result_str,
                "error": None
            }

        except Exception as e:
```

Locate (error path, further down in the same `except` block):

```python
            error_parts.append("")
            error_parts.append("Fix this error in your next code block.")

            return {
                "success": False,
                "output": stdout_capture.getvalue(),
                "result": None,
                "error": "\n".join(error_parts)
            }
```

Replace with:

```python
            error_parts.append("")
            if isinstance(e, MemoryError):
                error_parts.append(
                    "This ran out of memory before crashing the whole kernel. "
                    "Process data in smaller chunks (e.g. read the file backed/lazily, "
                    "subset cells/genes, or process per-sample), and free (`del`) large "
                    "intermediate variables you no longer need."
                )
            else:
                error_parts.append("Fix this error in your next code block.")

            self._cleanup_after_execution()

            return {
                "success": False,
                "output": stdout_capture.getvalue() + _memory_warning(),
                "result": None,
                "error": "\n".join(error_parts)
            }
```

### Root cause 2: duplicate native runtimes (`libomp`) from pip-bundled wheels — THE segfault

This is the primary cause of the hard crashes, and it is **an environment/packaging
problem, not a code problem.** The symptom is a genuine `SIGSEGV` (confirmed via the
macOS crash reports in `~/Library/Logs/DiagnosticReports/python3.11-*.ips`, faulting
thread stack rooted in `libhdf5`, called from h5py during a `.h5ad` read).

**A false lead to avoid.** The crash stack points *into* `libhdf5`, so the obvious
first guess is "bad HDF5 version" — specifically that `h5py>=3.13` bundles the new
HDF5 2.0.0 C library. Downgrading to `h5py<3.13` (HDF5 1.x) was tried and **the
kernel still crashed**, with the new crash report faulting inside `libhdf5.200.dylib`
(the 1.x library). So the HDF5 major version is a **red herring** — do not "fix" this
by pinning h5py. The crash lands in libhdf5 because that is simply the code running
when the process's already-corrupted heap is finally touched; the corruption happens
earlier and elsewhere.

**The actual root cause.** The original environment is built entirely with `pip`
(see the pre-fix `setup_env.sh`, which does `conda create ... python=3.11` then
`pip install -r requirements.txt`). Every native-extension **pip wheel bundles its
own private copy of the native libraries it needs.** In this stack that means:

- `torch` ships `torch/lib/libomp.dylib`
- `scikit-learn` ships `sklearn/.dylibs/libomp.dylib`

Two **independent LLVM OpenMP runtimes** (`libomp`) get loaded into one process.
LLVM OpenMP is not designed to coexist with a second copy of itself in the same
process; the result is heap/thread-local-storage corruption that manifests as a
`SIGSEGV` at an arbitrary later allocation — frequently inside `libhdf5` on a
`.h5ad` read, which is why the stack is misleading. (`KMP_DUPLICATE_LIB_OK=TRUE`,
from Root cause 1, only silences Intel's `libiomp5` *init check*; it does **not**
make two `libomp` copies safe to co-load.)

Confirm the duplicate on any affected env:

```bash
find "$(conda info --base)/envs/<env>" -iname "libomp*.dylib" -o -iname "libiomp*.dylib"
# Two DISTINCT files (one under torch/lib, one under sklearn/.dylibs) = the bug.
```

**The fix: build the native/scientific core from conda-forge, not pip.** conda-forge
links `torch`, `scikit-learn`, `h5py`, `numba`, etc. against a **single shared**
`llvm-openmp` package and a single `libhdf5` (the per-package `.dylib`s become
symlinks to the one shared copy). One OpenMP runtime, one HDF5 → no corruption, no
crash. This is the durable fix; the Root-cause-1 changes remain as defense-in-depth.

> ⚠️ **Do NOT overlay conda-forge onto an existing all-pip env**
> (`conda install -c conda-forge ...` into the running env). conda-forge and pip
> both try to manage the same packages and collide — in practice this left scipy
> half-installed and unimportable (`scipy._cyutility does not export expected C
> function`). Build a **fresh** env instead.

**Fix — Step 5.** Rewrite `setup_env.sh` so the native/scientific core is created
from conda-forge and only the remaining packages come from pip. Replace the
`Step 1` / `Step 2` block (the `conda create -n "$ENV_NAME" python=3.11 -y` line
through `pip install -r "$SCRIPT_DIR/resource/requirements.txt"`) with the
conda-forge-first version now in `setup_env.sh` — key points:

- `conda create -n "$ENV_NAME" -c conda-forge` installs: `python=3.11`,
  `"numpy<2.2"` (Numba/Scanpy pin), `scipy pandas scikit-learn pytorch h5py
  "hdf5=1.*" llvm-openmp numba llvmlite matplotlib seaborn python-igraph leidenalg
  louvain pyarrow anndata scanpy squidpy`.
- Then `pip install -c <constraints> -r resource/requirements.txt`, where the
  constraints file pins each conda-forge-provided package to the exact installed
  version so pip treats them as satisfied and never re-fetches a PyPI wheel (which
  would reintroduce a bundled `libomp` and bring the crash back).

**Fix — Step 6.** Move the native/scientific core OUT of `resource/requirements.txt`.
That file must list **only pip-only packages** (langchain*, scvi-tools,
cell2location, gget, biopython, jupyter, cellphonedb, liana, SpaGCN, GraphST, POT,
scvelo, cellrank, mofapy2, etc.). Remove `numpy`, `scipy`, `pandas`, `scikit-learn`,
`scanpy`, `squidpy`, `anndata`, `matplotlib`, `seaborn`, `leidenalg`, and any `h5py`
line from it — those are now installed by conda-forge in `setup_env.sh`. Add a
header explaining why the core is absent (see the current `requirements.txt`).
**Do NOT add an `h5py<3.13` pin** — that was the red-herring "fix"; the version is
irrelevant once there is a single shared `libomp`/`libhdf5`.

**Fix — Step 7 (existing broken/affected env).** Do not try to repair an all-pip env
in place. Create a fresh env with the rewritten `setup_env.sh`
(`./setup_env.sh spatial_agent_cf`), verify it (below), then point the Jupyter
kernel at it:

```bash
conda run -n spatial_agent_cf python -m ipykernel install --user \
    --name spatial_agent_cf --display-name "Python (spatial_agent_cf)"
```

Some pip dependencies (`louvain`, `pyarrow`) try to compile from source under a
too-new setuptools and fail; that is why they are in the conda-forge list above.
If a *different* pip dep fails to build, install it from conda-forge, add it to the
core list + constraints, and re-run pip.

### Root cause 3 (resolved): malformed sparse `X` (out-of-range indices) segfaulting scipy

After the conda-forge env fixed the native-library corruption, a *different* crash was
still seen on `spatial_agent_cf`. It confirmed the Root-cause-2 fix held (loaded images
showed `libhdf5.310.dylib` and a single `libomp.dylib`), but the kernel still died.

**Diagnosis via faulthandler.** The first crash report only showed a garbage-collector
stack (`visit_decref` / `dict_traverse` / `gc_collect`), which *looks* like a C-extension
refcount bug but was a red herring — it was just the GC tripping over an already-corrupted
heap. Enabling `faulthandler` (writing to `spatialagent_faulthandler.log`, see below) on
the next reproduction gave the real Python stack:

```
scipy/sparse/_compressed.py:685   _minor_index_fancy        <- SIGSEGV / SIGABRT
scipy/sparse/_csr.py:275          _get_sliceXarray
anndata/_core/index.py:202        _subset_sparse
scanpy/preprocessing/_simple.py:294  filter_genes
spatialagent/tool/analytics.py:96    preprocess_spatial_data  <- sc.pp.filter_genes(adata, min_cells=5)
```

**Root cause: a malformed CSR matrix in the input `.h5ad`, not a library or env bug.**
Inspecting `experiments/xenium_breast_raw.h5ad`:

```
X: csr_matrix  shape (209467, 300)   nnz 12,575,525
X.indices.max() == 541   but   n_vars == 300     <- 1.7% of nonzeros point at columns >= 300
```

The column indices reference up to 541, but the matrix declares only 300 columns. This is
produced when a loader builds `csr_matrix((data,(row,col)), shape=(n_cells, 300))` using
the raw **full-feature** Xenium column indices (280 genes + control/blank codewords ≈ 542
features) while `var`/shape only covers the 300 panel targets. `scipy.sparse` does **not**
validate `col < n_cols` at construction, so the matrix is malformed from birth; the first
column-fancy-index operation (`filter_genes` -> `adata[:, mask]`) reads out of bounds and
crashes the process (sometimes a catchable `ValueError: negative dimensions are not
allowed`, sometimes a hard SIGSEGV/SIGABRT, depending on the exact allocation state — the
same corruption, two faces).

**Fixes applied.**
- `spatialagent/tool/utils.py` — new `validate_and_repair_anndata_X(adata, repair=True)`:
  detects a sparse `X` whose indices fall outside `[0, n_cols)` and either raises a clear
  `ValueError` (repair=False) or rebuilds a well-formed CSR by dropping the out-of-range
  entries (repair=True). It reconstructs the COO row vector from `indptr` by hand because
  `X.tocoo()` itself re-validates and would raise on the bad indices.
- `spatialagent/tool/analytics.py` — `preprocess_spatial_data` calls the guard right after
  `sc.read_h5ad`, so a malformed matrix can never again segfault the kernel there.
- The specific bad file was repaired on disk (out-of-range control-codeword columns
  dropped; `indices.max` 541 -> 299), with the original preserved as
  `experiments/xenium_breast_raw.corrupt.h5ad`. The upstream loader that produced it
  (ad-hoc LLM code in an earlier run) should build `X` and `var` consistently — keep all
  features in both, or subset both by a boolean mask (which subsets `X`'s columns too).
- `spatialagent/tool/analytics.py` — follow-on fix: once the crash was gone, the same
  `preprocess_spatial_data` hit a *clean, catchable* error (not a crash) —
  `numpy ... _UFuncOutputCastingError: Cannot cast ufunc 'divide' output from
  dtype('float64') to dtype('uint64')` in `sc.pp.normalize_per_cell`. Raw spatial counts
  are stored as (unsigned) integers, and scanpy normalizes in place, which cannot cast the
  float result back to an integer dtype. The tool now casts an integer `X` to `float32`
  right after the malformed-matrix guard.

**End-to-end verification.** After all three fixes, `preprocess_spatial_data` runs to
completion on the real 209k-cell file:
`Successfully preprocessed data: 201424 cells, 299 genes. Saved to preprocessed.h5ad`
(load -> QC -> normalize -> PCA -> neighbors -> UMAP -> save, exit 0, no crash).

**faulthandler instrumentation (kept).** `spatialagent/__init__.py` calls
`faulthandler.enable(file=<repo>/spatialagent_faulthandler.log, all_threads=True)`. When a
Jupyter kernel dies from a native crash its stderr usually never reaches the notebook cell,
so the traceback is written to that log file instead — read it post-mortem to pinpoint any
future hard crash. The log is gitignored.

### Recommended: the malformed-sparse-`X` guard, with visible repair reporting

This is the durable, reproducible form of the Root-cause-3 fix. Apply it to any clean
checkout so bad input data can never again segfault the kernel — and so that when a repair
*does* happen, the user can actually tell. **The guard must be loud: a silent auto-repair
that mutates the data is worse than a crash, because the user never learns their input was
malformed.** Report on all three surfaces below.

**Step A — add the guard to `spatialagent/tool/utils.py`.** A function that detects a sparse
`X` whose CSR/CSC `indices` fall outside `[0, n_cols)` and either raises a clear `ValueError`
(`repair=False`) or rebuilds a well-formed CSR by dropping the out-of-range entries
(`repair=True`). Two implementation points that are easy to get wrong:

- **Rebuild from the raw `indptr`/`indices`/`data` arrays by hand** — do NOT call
  `X.tocoo()` / other scipy conversion helpers first. Those re-validate the matrix and raise
  `ValueError: axis 1 index N exceeds matrix dimension M` on exactly the malformed input you
  are trying to repair. Reconstruct the COO row vector with
  `np.repeat(np.arange(n_rows), np.diff(indptr))`, mask to in-range entries, then build a
  fresh `csr_matrix((data[keep], (row[keep], col[keep])), shape=(n_rows, n_cols))`.
- **Record the outcome in `adata.uns["x_validation"]` on every path** — `{"status": "ok",
  "n_dropped": 0}` when the matrix is well-formed (or empty/dense), and
  `{"status": "repaired", "n_dropped": …, "original_max_col": …, "n_cols": …, "detail": …}`
  when it repairs. Writing the `"ok"` record too matters: a *present* `x_validation` with
  `status == "ok"` is positive proof the check ran, so its absence (rather than ambiguous
  silence) is what tells you the guard didn't execute.

**Step B — make the repair visible on three surfaces (the point of this section).** A
`logging.warning` alone is not enough — in Jupyter it goes to stderr, depends on logging
configuration, and never reaches the agent's tool observation. On the repair path, emit:

1. **A printed banner** (`print(...)`, not just `logging`) — a fenced, emoji-marked block
   naming the corruption and the repair. `print()` shows in the notebook cell output *and* is
   captured into the agent's tool observation; keep the `logging.warning` as well for
   configured log handlers.
2. **The persisted `adata.uns["x_validation"]` record** from Step A — it is written into any
   `.h5ad` saved from that object (e.g. `preprocessed.h5ad`), so the user can confirm a repair
   long after the run with `sc.read_h5ad(path).uns["x_validation"]`.
3. **The calling tool's return string** — `preprocess_spatial_data` reads
   `adata.uns.get("x_validation")` after the guard and, if `status == "repaired"`, appends a
   `NOTE: input X was malformed and was auto-repaired …` line to its return value. The return
   value is what the agent sees, so this is what makes the agent *tell the user* rather than
   silently proceeding.

**Step C — wire the guard into `preprocess_spatial_data`** (`spatialagent/tool/analytics.py`)
immediately after `sc.read_h5ad`, before any QC/`filter_genes` step, with `repair=True`. Then
append the `x_validation` note to the tool's return string as in Step B.3.

Verify the reporting works by pointing the guard at a known-malformed file (keep a corrupt
sample around, e.g. `experiments/xenium_breast_raw.corrupt.h5ad`) and confirming the printed
banner appears, `adata.uns["x_validation"]["status"] == "repaired"`, and the drop count is
non-zero. See the Root-cause-3 verification snippet in "Verifying the fixes on a new system"
below for a minimal synthetic-matrix check that needs no data file.

> Note on this repo's state: the one bad file was already repaired on disk (`indices.max`
> 541 → 299), so a rerun reports `status: "ok"` with no banner — that is the guard working,
> not the guard skipped. The malformed original is preserved as
> `experiments/xenium_breast_raw.corrupt.h5ad` for testing the repair path.

### Recommended: a proper `load_xenium` tool (fixes the root cause upstream)

The guard above is defensive — it stops a malformed matrix from crashing the kernel. But
the malformed matrix should never be *created* in the first place. It was created because
**the repo had no Xenium loader**: every analytics tool takes an `adata_path` to an
existing `.h5ad`, and the `annotation.md` skill's data-loading step just does
`sc.read_h5ad("path/to/data.h5ad")` — it assumes the data is already an `.h5ad`. So the
very first step of a Xenium run (raw `.zarr.zip` → `.h5ad`) had no sanctioned code path,
and the agent hand-wrote a loader in the REPL each time. That hand-written loader made the
classic Xenium mistake: the 10x `cell_feature_matrix` holds ~540 features (real genes PLUS
negative-control probes, control/unassigned codewords, and a `Total transcripts` aggregate
row), but only ~280 are genes — trimming `var` to the gene panel while leaving `X` at full
width yields the out-of-range CSR. It is a **predictable, recurring** class of error, not a
one-off typo, precisely because there was no vetted loader to lean on.

**Fix: `spatialagent/tool/analytics.py` → `load_xenium` (a `@tool`).** Reads
`cell_feature_matrix.zarr.zip` (via a `zarr.storage.ZipStore` — the 10x store is zarr v2
inside a zip; a plain `zarr.open(path)` raises `GroupNotFoundError`) and `cells.zarr.zip`,
and builds the AnnData so `X` and `var` are **constructed together and subset together**:

- `X` = the canonical top-level CSC arrays (`cell_features/{data,indices,indptr}`, where
  `indptr` length = `n_features + 1`, `indices` = cell row indices) → `csc_matrix(...,
  shape=(n_cells, n_features)).tocsr()`.
- `var` index = `feature_keys` (gene symbols), with `feature_id` and `feature_type`
  columns from the store's `cell_features` attrs.
- `genes_only=True` (default) subsets to `feature_type == "gene"` **via a boolean mask**,
  which subsets `X`'s columns in lockstep — the one operation the hand-written loader got
  wrong. Never trim `var` alone.
- `obs`/`obsm['spatial']` from `cells.zarr.zip` `cell_summary`; canonical Xenium cell ids
  decoded from the `[N,2]` uint32 encoding.
- Calls the Root-cause-3 guard as belt-and-suspenders (always `status: "ok"` here) and
  records provenance in `adata.uns['xenium_load']`.

Wiring: `load_all_tools` (`spatialagent/agent/utils.py`) auto-discovers any `@tool` in the
analytics module, so no registry edit is needed beyond defining the function; it is also
added to `spatialagent/tool/__init__.py`'s imports/`__all__`. `annotation.md` gained a
"Step 0: Load Raw Vendor Output" section directing the agent to `load_xenium` instead of
hand-writing a zarr loader.

Verified on the real dataset: `load_xenium` produces `(209467 cells × 280 genes)` with
`indices.max 279 < n_vars 280`, `obsm['spatial']` populated, and `sc.pp.filter_genes` runs
with no crash — i.e. the corruption cannot occur through this path. Non-Xenium platforms
(MERFISH/CosMx/Visium) still need their own loaders or already-`.h5ad` input; the guard
remains the safety net for any loader, hand-written or not.

### After applying the fixes

The env change requires selecting the new kernel (or restarting it) in any running
notebook. The Root-cause-1 `spatialagent/__init__.py` env vars are only read at
process start, so a kernel restart is required for those too.

### Verifying the fixes on a new system

```bash
ENV=spatial_agent_cf   # the conda-forge-built env

# 1. Exactly ONE physical libomp is loadable (the torch/sklearn copies must be
#    symlinks to the single shared llvm-openmp, not distinct files).
python - "$ENV" <<'PY'
import subprocess, sys, os
base = subprocess.run(["conda","info","--base"],capture_output=True,text=True).stdout.strip()
root = f"{base}/envs/{sys.argv[1]}"
reals = set()
for dirpath,_,files in os.walk(root):
    for f in files:
        if f.startswith(("libomp","libiomp")) and f.endswith(".dylib"):
            reals.add(os.path.realpath(os.path.join(dirpath,f)))
print("distinct physical libomp files:", reals)
assert len(reals) == 1, "MORE THAN ONE libomp -> crash risk remains"
print("single shared libomp OK")
PY

# 2. Thread/OpenMP env vars take effect on import (Root cause 1)
conda run -n "$ENV" python -c "
import spatialagent, os
assert os.environ.get('KMP_DUPLICATE_LIB_OK') == 'TRUE'
assert os.environ.get('OMP_NUM_THREADS') == '4'
print('env vars OK')
"

# 3. The previously-crashing workflow: torch + sklearn + scanpy co-loaded, with
#    repeated hdf5 I/O, in one process. Run in a subprocess so a segfault is
#    reported as a negative return code instead of killing this shell.
conda run -n "$ENV" python - <<'PY'
import subprocess, sys
code = (
    "import torch, sklearn, numpy as np\n"
    "import scanpy as sc\n"
    "a = sc.AnnData(np.random.rand(2000, 50).astype('float32'))\n"
    "torch.mm(torch.randn(256,256), torch.randn(256,256))\n"
    "from sklearn.decomposition import PCA; PCA(10).fit_transform(a.X)\n"
    "import tempfile, os\n"
    "p = os.path.join(tempfile.gettempdir(), '_verify.h5ad')\n"
    "for _ in range(12):\n"
    "    a.write_h5ad(p); b = sc.read_h5ad(p); assert b.shape == a.shape\n"
    "print('STRESS PASS: no crash')\n"
)
r = subprocess.run([sys.executable, '-c', code])
print('return code', r.returncode, '(negative => killed by signal, -11 = segfault)')
assert r.returncode == 0
PY

# 4. REPL cleanup: a figure opened in one execute() call should be closed by the next
conda run -n "$ENV" python -c "
from spatialagent.tool.coding import _StatefulPythonREPL
repl = _StatefulPythonREPL()
repl.execute('import matplotlib.pyplot as plt; fig, ax = plt.subplots()')
r = repl.execute('print(len(plt.get_fignums()))')
assert r['output'].strip() == '0', r
print('REPL figure cleanup OK')
"

# 5. Root cause 3 guard: a malformed sparse X (out-of-range column indices) must be
#    repaired instead of segfaulting when column-indexed.
conda run -n "$ENV" python -c "
import numpy as np, scipy.sparse as sp, anndata as ad
from spatialagent.tool.utils import validate_and_repair_anndata_X
# Build a deliberately malformed CSR: shape says 3 cols, but an index is 7.
data = np.array([1, 1, 1], dtype=np.int32)
indices = np.array([0, 7, 2], dtype=np.int32)   # 7 is out of range for 3 columns
indptr = np.array([0, 2, 3], dtype=np.int32)
X = sp.csr_matrix((data, indices, indptr), shape=(2, 3))
a = ad.AnnData(X=X)
validate_and_repair_anndata_X(a, repair=True, context='selftest')
assert int(a.X.indices.max()) < a.n_vars, 'repair failed'
_ = a.X[:, np.array([0, 1, 2])]   # would have segfaulted before the repair
print('malformed-matrix guard OK')
"
```
