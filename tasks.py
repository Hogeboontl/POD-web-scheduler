import subprocess
import os
from time import sleep
from celery_web import celery
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy import URL
import sys
from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.getenv('WEB_LOCATION')) 
from models.models import Training_Data, Post_Processing_Data, User
import redis
from settings.workflow_settings  import WORKFLOW_STEPS, POST_STEPS
from settings.settings import url_object
import time


# append more to this as it grows
WORKFLOW_GROUPS = [
    (WORKFLOW_STEPS, Training_Data),
    (POST_STEPS, Post_Processing_Data)
]

engine = create_engine(url_object)
Session = sessionmaker(bind=engine)

def build_arg_string(config):
    args = []
    for key, value in config.items():
        args.append(f"--{key} {value}")
    return " ".join(args)



@celery.task(bind=True)
def submit_and_monitor_job(self, email, upload_dir, config, request_id):
    session = Session()
    arg_string = build_arg_string(config)
    r = redis.Redis()

    active_key = f"active_job:{email}"
    current_request_key = f"current_request:{email}"

    terminal = {"COMPLETED", "FAILED", "CANCELLED"}
    pubsub = None

    #ensure slurm output folder exists
    os.makedirs("slurm", exist_ok=True)


    try:
        # ALWAYS register this as the latest request immediately on entry
        # Older tasks will see this and self-terminate
        r.set(current_request_key, request_id, ex=3600)

        # CANCEL ANY PREVIOUSLY ACTIVE SLURM JOB
        old = r.hgetall(active_key)
        old_job_id = old.get(b"job_id")
        old_request_id = old.get(b"request_id")

        if old_job_id and old_request_id and old_request_id.decode() != request_id:
            subprocess.run(["scancel", old_job_id.decode()], capture_output=True)
            cancel_msg = f"CANCELLED:{old_job_id.decode()}:{old_request_id.decode()}"
            r.rpush(f"job_status_cache:{old_request_id.decode()}", cancel_msg)
            r.expire(f"job_status_cache:{old_request_id.decode()}", 3600)
            r.publish(f"job_status:{email}", cancel_msg)

        # yield briefly so that if multiple tasks fired simultaneously,
        # the latest one has time to overwrite current_request_key 
        time.sleep(0.5)

        if r.get(current_request_key).decode() != request_id:
            # A newer task has already registered itself — we are stale, exit.
            return

        # GET USER CONFIG (save to a separate variable, never overwrite)
        user_row = session.query(User).filter_by(email=email).first()

        # SUBSCRIBE BEFORE SUBMITTING to avoid missing early events
        pubsub = r.pubsub()
        pubsub.subscribe(f"job_status:{email}")

        # SUBMIT JOB
        result = subprocess.run(
            f"sbatch --cpus-per-task={user_row.cores} --mem={user_row.memory_gb}G "
            f"run_pod_job.sh {arg_string} {request_id} {email}",
            shell=True,
            capture_output=True,
            text=True,
            check=True
        )
        job_id = result.stdout.strip().split()[-1]

        # SET ACTIVE JOB
        r.hset(active_key, mapping={
            "job_id": job_id,
            "request_id": request_id,
            "status": "SUBMITTED"
        })
        r.expire(active_key, 3600)

        # PUBLISH INITIAL STATUS
        current_status = "SUBMITTED"
        msg = f"{current_status}:{job_id}:{request_id}"
        r.publish(f"job_status:{email}", msg)
        r.rpush(f"job_status_cache:{request_id}", msg)
        r.expire(f"job_status_cache:{request_id}", 3600)

        # Celery replay — check script cache for terminal state
        already_terminal = False
        script_terminal = {"SCRIPT_DONE", "FAILED", "CANCELLED"}
        for item in r.lrange(f"job_script_cache:{request_id}", 0, -1):
            parts = item.decode().split(":")
            if len(parts) < 3:
                continue
            status, msg_job_id, msg_request_id = parts
            if msg_request_id != request_id or msg_job_id != job_id:
                continue
            if status in script_terminal:
                current_status = status
                already_terminal = True
                break

        # LIVE STREAM — filter strictly by request_id to drop stale script noise
        if not already_terminal:
            for message in pubsub.listen():
                if message["type"] != "message":
                    continue
                parts = message["data"].decode().split(":")
                if len(parts) < 3:
                    continue
                status, msg_job_id, msg_request_id = parts

                if msg_request_id != request_id:
                    continue

                current_status = status
                if status in script_terminal:
                    break

        # UPDATE DB ON COMPLETION
        if current_status == "SCRIPT_DONE":
            action = config["task"]
            found = False
            for groups, model in WORKFLOW_GROUPS:
                if found:
                    break
                for step in groups.values():
                    if step["task"] == action and step["on_complete"]:
                        # Use a separate variable — never overwrite user_row
                        target_row = session.query(model).filter_by(email=email).first()
                        setattr(target_row, step["on_complete"], True)
                        session.commit()
                        found = True
                        break

            current_status = "COMPLETED"
            completed_msg = f"COMPLETED:{job_id}:{request_id}"
            r.publish(f"job_status:{email}", completed_msg)
            r.rpush(f"job_status_cache:{request_id}", completed_msg)
            r.expire(f"job_status_cache:{request_id}", 3600)
            print(f"[CELERY] publishing COMPLETED for {request_id}")
            cache_contents = r.lrange(f"job_status_cache:{request_id}", 0, -1)
            print(f"[CELERY] job_status_cache after COMPLETED push: {[i.decode() for i in cache_contents]}")
                        

        r.hset(active_key, "status", current_status)

    except subprocess.CalledProcessError as e:
        print(f"sbatch failed for {email}/{request_id}")
        print(f"stdout: {e.stdout}")
        print(f"stderr: {e.stderr}")
        print(f"returncode: {e.returncode}")
        msg = f"SUBMIT_FAILED:None:{request_id}"
        r.publish(f"job_status:{email}", msg)
        r.rpush(f"job_status_cache:{request_id}", msg)
        r.expire(f"job_status_cache:{request_id}", 3600)

    finally:
        session.close()
        if pubsub is not None:
            try:
                pubsub.unsubscribe()
                pubsub.close()
            except Exception:
                pass


