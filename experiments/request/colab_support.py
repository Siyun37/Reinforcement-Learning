"""Analysis-only additions around the submitted environment and evaluator."""
from collections import Counter
import json
from pathlib import Path
import os
import queue
import signal
import subprocess
import threading
import time

import evaluate
from contracts import Action
from gym_env import RescueGymEnv


class DiagnosticRescueEnv(RescueGymEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.chosen_actions = Counter()
        self.invalid_by_type = Counter()
        self.moves = 0
        self.visited = {self.core.robot_pos}
        return result

    def step(self, action):
        result = super().step(action)
        _, _, terminated, truncated, info = result
        name = Action(int(action)).name
        self.chosen_actions[name] += 1
        self.invalid_by_type[name] += int(not info['action_valid'])
        self.moves += int(self.core.robot_moved)
        self.visited.add(self.core.robot_pos)
        if terminated or truncated:
            self.last_episode_analysis.update(
                action_counts=dict(self.chosen_actions),
                invalid_action_counts=dict(self.invalid_by_type),
                robot_moves=self.moves, unique_robot_cells=len(self.visited))
        return result


_base_summarize = evaluate.summarize


def diagnostic_summary(rows):
    result = _base_summarize(rows)
    ticks = sum(r['ticks'] for r in rows)
    actions = Counter()
    for row in rows:
        actions.update(row.get('action_counts', {}))
    result.update(
        invalid_action_fraction=sum(r['invalid_actions'] for r in rows) / ticks,
        robot_moved_fraction=sum(r.get('robot_moves', 0) for r in rows) / ticks,
        mean_unique_robot_cells=sum(r.get('unique_robot_cells', 0) for r in rows) / len(rows),
        b_joined_rate=sum(r['b_join_tick'] is not None for r in rows) / len(rows),
        action_counts=dict(actions.most_common()))
    return result


def install_diagnostics():
    # These references are used only by evaluation; policy inputs stay identical.
    evaluate.RescueGymEnv = DiagnosticRescueEnv
    evaluate.summarize = diagnostic_summary


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def show_status(run_dir):
    root = Path(run_dir)
    path = root / 'progress.json'
    if not path.exists():
        raise FileNotFoundError(f'progress.json 없음: 실제 출력 경로를 확인하세요: {root}')
    p = json.loads(path.read_text())
    print(f"{p['kind']} seed={p['seed']} phase={p['phase']} "
          f"tick={p['training_ticks']:,}/{p['target_ticks']:,} "
          f"elapsed={p['elapsed_seconds']/60:.1f}min")
    print('latest window:', p['recent_window'])
    curve = root / 'validation_curve.json'
    if curve.exists():
        for r in json.loads(curve.read_text())[-5:]:
            print({k: r.get(k) for k in (
                'training_ticks', 'both_rescued_rate', 'mean_rescued',
                'invalid_action_fraction', 'robot_moved_fraction', 'b_joined_rate')})
    print('completion.json:', (root / 'completion.json').exists())


def run_logged(command, log_path, *, heartbeat_seconds=30):
    """Stream subprocess output; the console log lives outside train's output dir."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    started = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, env=environment)
    messages = queue.Queue()

    def read():
        try:
            for line in process.stdout:
                messages.put(line)
        finally:
            messages.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        with path.open('w', encoding='utf-8') as log:
            while True:
                try:
                    line = messages.get(timeout=heartbeat_seconds)
                except queue.Empty:
                    line = (f'PROCESS ALIVE pid={process.pid} elapsed={time.monotonic()-started:.0f}s; '
                            '학습/검증의 실제 진행은 progress.json과 validation_curve.json에서 확인\n')
                if line is None:
                    break
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    except KeyboardInterrupt:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        process.stdout.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Read status without the busy notebook kernel.')
    parser.add_argument('run_dir')
    show_status(parser.parse_args().run_dir)
