# Shared by the shell scripts. PYTHON: the interpreter to use (see README). Paths come from paths.py.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); PY=${PYTHON:-python3}; REPO=$(cd "$HERE/../../.." && pwd)
case "$PY" in */*) PY=$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY") ;; esac
if [ -n "${SIGNS_DATA:-}" ]; then SIGNS_DATA=$(cd "$SIGNS_DATA" && pwd) || exit 1; export SIGNS_DATA; fi
export PYTHONPATH="$HERE:$REPO/tools/motion-pipeline/src:$REPO/packages/sign-dsl/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1  # The steps run several processes themselves.
RUN=$("$PY" -c "import paths; print(paths.RUN)") || exit 1
