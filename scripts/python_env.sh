# Sourced by the launchers after they change to the repository root. Sets and exports PY, the python that
# runs the project, unless PY is already set. Order: the active conda environment (when it is not base),
# then an environment named in PY_ENVS (default: attacker-detector, the name in environment.yml) in the
# conda installation (CONDA_BASE, else the one conda runs from). Exits when none is found.
if [[ -n ${PY:-} ]]; then
  PY=$(command -v "$PY" || true)
elif [[ -n ${CONDA_PREFIX:-} && ${CONDA_DEFAULT_ENV:-base} != base && -x $CONDA_PREFIX/bin/python ]]; then
  PY=$CONDA_PREFIX/bin/python
else
  _conda_base=${CONDA_BASE:-}
  [[ -z $_conda_base && -n ${CONDA_EXE:-} ]] && _conda_base=$(dirname "$(dirname "$CONDA_EXE")")
  [[ -z $_conda_base ]] && _conda_base=$(conda info --base 2>/dev/null || true)
  for _env in ${PY_ENVS:-attacker-detector}; do
    if [[ -n $_conda_base && -x $_conda_base/envs/$_env/bin/python ]]; then PY=$_conda_base/envs/$_env/bin/python; break; fi
  done
  unset _conda_base _env
fi
[[ -n ${PY:-} && -x $PY ]] || { echo "No python of the project environment found: activate it or set PY." >&2; exit 1; }
export PY
