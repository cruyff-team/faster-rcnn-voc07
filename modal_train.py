"""Train Faster R-CNN (VGG-16) on VOC2007 trainval on a Modal GPU, evaluate on VOC2007 test, bring results back.

  PYTHONIOENCODING=utf-8 modal run modal_train.py --run-name full_s2015                       # full 80k run
  FRCNN_RETRIES=0 FRCNN_TIMEOUT_H=0.5 PYTHONIOENCODING=utf-8 modal run modal_train.py --run-name timing --train-args "--iters 300 --log-every 20 --test-subset 200"

Run it in the foreground (never --detach) so stopping the local job stops the remote run.
Outputs live on Volume 'frcnn-voc07' under /vol/runs/<run-name>/ and are copied to ./runs/<run-name>/ at the end.
Training resumes from /vol/runs/<run-name>/checkpoints/last.pt (preemption retries, or a re-launch with the same name).
"""
# --- Windows aiohttp/aiodns DNS workaround (team notebook): must run before importing modal ---
import aiohttp.connector
import aiohttp.resolver
aiohttp.resolver.DefaultResolver = aiohttp.connector.DefaultResolver = aiohttp.resolver.ThreadedResolver

import os
import pathlib
import shlex

import modal

HERE = pathlib.Path(__file__).parent
ASSETS = HERE.parent / 'assets'
VGG_URL = 'https://download.pytorch.org/models/vgg16-397923af.pth'
GPU = os.environ.get('FRCNN_GPU', 'A10')
RETRIES = int(os.environ.get('FRCNN_RETRIES', '1'))  # each retry resumes from last.pt; 0 for the timing run
TIMEOUT_H = float(os.environ.get('FRCNN_TIMEOUT_H', '7'))  # set e.g. 0.5 for the timing run so a hang can't burn credit

app = modal.App('frcnn-voc07')
vol = modal.Volume.from_name('frcnn-voc07', create_if_missing=True)
image = (
    modal.Image.from_registry('pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime')
    .run_commands(f"python -c \"import urllib.request as u; u.urlretrieve('{VGG_URL}', '/vgg16-397923af.pth')\"")
    .add_local_file(HERE / 'voc.py', '/code/voc.py')
    .add_local_file(HERE / 'model.py', '/code/model.py')
    .add_local_file(HERE / 'voc_eval.py', '/code/voc_eval.py')
    .add_local_file(HERE / 'train.py', '/code/train.py')
    .add_local_file(HERE / 'eval.py', '/code/eval.py')
)


@app.function(image=image, gpu=GPU, cpu=4.0, memory=8192, volumes={'/vol': vol}, timeout=int(TIMEOUT_H * 3600),
              retries=modal.Retries(max_retries=RETRIES, initial_delay=10.0))
def train(run_name: str, train_args: str):
    import subprocess, threading, time
    out = f'/vol/runs/{run_name}'
    os.makedirs(out, exist_ok=True)
    with open(f'{out}/gpu_check.txt', 'a') as f:
        f.write(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
        import torch
        assert torch.cuda.is_available(), 'CUDA not available'
        f.write(f'torch.cuda.get_device_name() = {torch.cuda.get_device_name()}\n')
    print('GPU:', torch.cuda.get_device_name(), flush=True)
    os.makedirs('/data', exist_ok=True)
    for t in ('VOCtrainval_06-Nov-2007.tar', 'VOCtest_06-Nov-2007.tar'):
        sub = 'trainval' if 'trainval' in t else 'test'
        os.makedirs(f'/data/{sub}', exist_ok=True)
        subprocess.run(['tar', '-xf', f'/vol/data/{t}', '-C', f'/data/{sub}'], check=True)
    stop = threading.Event()

    def committer():  # make checkpoints/logs durable while training runs
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:  # noqa
                print('commit failed', e, flush=True)
    threading.Thread(target=committer, daemon=True).start()
    cmd = ['python', '/code/train.py', '--trainval-root', '/data/trainval/VOCdevkit/VOC2007',
           '--test-root', '/data/test/VOCdevkit/VOC2007', '--vgg-weights', '/vgg16-397923af.pth',
           '--out', out, '--workers', '3'] + shlex.split(train_args)
    print(' '.join(cmd), flush=True)
    t0 = time.time()
    with open(f'{out}/stdout.txt', 'a') as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd='/code')
        for line in p.stdout:
            print(line, end='', flush=True); log.write(line); log.flush()
        rc = p.wait()
    stop.set()
    with open(f'{out}/wallclock.txt', 'a') as f:
        f.write(f'container wall-clock seconds (train.py incl. eval): {time.time() - t0:.1f} rc={rc}\n')
    vol.commit()
    if rc != 0:
        raise RuntimeError(f'train.py exited with {rc}')


@app.local_entrypoint()
def main(run_name: str = 'full_s2015', train_args: str = '', fetch_only: bool = False):
    # 1) data onto the Volume once (tars only, checked against the md5s logged in assets/voc2007/checksums.txt)
    try:
        have = {e.path.rstrip('/').split('/')[-1]: e.size for e in vol.listdir('/data')}
    except Exception:  # noqa  (no /data yet)
        have = {}
    sizes = {'VOCtrainval_06-Nov-2007.tar': 460032000, 'VOCtest_06-Nov-2007.tar': 451020800}
    print('on volume:', have)
    need = [t for t in sizes if have.get(t) != sizes[t]]
    if need:
        with vol.batch_upload() as b:
            for t in need:
                sub = 'trainval_tar' if 'trainval' in t else 'test_tar'
                b.put_file(str(ASSETS / 'voc2007' / sub / t), f'/data/{t}')
        print('uploading', need, flush=True)
        print('uploaded', need)
    # 2) train + eval remotely
    if not fetch_only:
        train.remote(run_name, train_args)
    # 3) bring results back
    dst = HERE / 'runs' / run_name
    (dst / 'checkpoints').mkdir(parents=True, exist_ok=True)
    for name in ('final_metrics.json', 'train_log.csv', 'stdout.txt', 'gpu_check.txt', 'wallclock.txt',
                 'checkpoints/final.pt'):
        try:
            with open(dst / name, 'wb') as f:
                for chunk in vol.read_file(f'runs/{run_name}/{name}'):
                    f.write(chunk)
            print('fetched', name)
        except Exception as e:  # noqa
            print('could not fetch', name, e)


@app.function(image=image, gpu=GPU, cpu=4.0, memory=8192, volumes={'/vol': vol}, timeout=1800)  # no retries
def eval_remote(run_name: str):
    """Re-evaluate a finished run's final.pt on all 4952 test images (separate container from training)."""
    import hashlib, subprocess
    import torch
    out = f'/vol/runs/{run_name}'
    ck = f'{out}/checkpoints/final.pt'
    sha = hashlib.sha256(open(ck, 'rb').read()).hexdigest()
    os.makedirs('/data/test', exist_ok=True)
    subprocess.run(['tar', '-xf', '/vol/data/VOCtest_06-Nov-2007.tar', '-C', '/data/test'], check=True)
    head = f'gpu {torch.cuda.get_device_name()}\ncheckpoint sha256 {sha}\n'
    r = subprocess.run(['python', '/code/eval.py', '--ckpt', ck, '--data-root', '/data/test/VOCdevkit/VOC2007',
                        '--workers', '3', '--metrics', f'{out}/final_metrics.json', '--out', f'{out}/eval_modal.json'],
                       capture_output=True, text=True, cwd='/code')
    text = head + r.stdout + r.stderr
    open(f'{out}/eval_modal_stdout.txt', 'w').write(text)
    vol.commit()
    return text


@app.local_entrypoint()
def eval_main(run_name: str = 'joint80k'):
    text = eval_remote.remote(run_name)
    print(text)
    dst = HERE / 'runs' / run_name
    (dst / 'eval_modal_stdout.txt').write_text(text, encoding='utf-8')
    with open(dst / 'eval_modal.json', 'wb') as f:
        for chunk in vol.read_file(f'runs/{run_name}/eval_modal.json'):
            f.write(chunk)
