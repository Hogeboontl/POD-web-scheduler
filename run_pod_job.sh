#!/bin/bash
#SBATCH --output=slurm/pod_%j.out
#SBATCH --error=slurm/pod_%j.err

set -eo pipefail

EMAIL="${@: -1}"
REQUEST_ID="${@: -2:1}"

source .env
$REDIS ping
STATUS_PUBLISHED=0  # guard against double-publish on ERR + exit

publish_status() {
    STATUS=$1
    # Write to script-owned cache (separate from Celery's cache)
    $REDIS PUBLISH "job_status:$EMAIL"          "${STATUS}:$SLURM_JOB_ID:$REQUEST_ID"
    $REDIS RPUSH   "job_script_cache:$REQUEST_ID" "${STATUS}:$SLURM_JOB_ID:$REQUEST_ID"
    $REDIS EXPIRE  "job_script_cache:$REQUEST_ID" 3600
}

# Atomic check-and-set via Lua — only updates active_job if this job is still current
cleanup_if_current() {
    $REDIS EVAL "
        local current = redis.call('HGET', KEYS[1], 'job_id')
        if current == ARGV[1] then
            redis.call('HSET', KEYS[1], 'status', ARGV[2])
        end
        return current
    " 1 "active_job:$EMAIL" "$SLURM_JOB_ID" "COMPLETED"
}

handle_cancel() {
    trap - TERM INT ERR  # disarm all traps to prevent re-entry
    if [ "$STATUS_PUBLISHED" -eq 0 ]; then
        STATUS_PUBLISHED=1
        publish_status "CANCELLED"
        cleanup_if_current
    fi
    exit 1
}

handle_error() {
    trap - ERR  # disarm ERR trap to prevent recursive fire
    if [ "$STATUS_PUBLISHED" -eq 0 ]; then
        STATUS_PUBLISHED=1
        publish_status "FAILED"
        cleanup_if_current
    fi
    exit 1
}

trap 'handle_cancel' TERM INT
trap 'handle_error'  ERR

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Cores: $SLURM_CPUS_PER_TASK"
echo "Memory: $(( SLURM_MEM_PER_NODE / 1024 )) GB"

source $env_path
conda activate $env_name

which python
python -V

publish_status "RUNNING"
STATUS_PUBLISHED=0  # reset — RUNNING was intentional, we still want FAILED/COMPLETED after

if python PyPOD-GP/run_pod_cpu.py "${@:1:$#-2}"; then
    STATUS_PUBLISHED=1
    publish_status "SCRIPT_DONE"
else
    STATUS_PUBLISHED=1
    publish_status "FAILED"
fi