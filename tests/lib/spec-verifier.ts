/**
 * Copyright 2026 The MediaPipe Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import readline from 'node:readline';
import type { SpecObservationEntry } from './observations-reporter';
import { resolveSpecDir } from './spec-source';

export interface SpecJudgment {
  status: string;
  details: string;
  note?: string | null;
  summary: string;
  checks: Array<{ name: string; pass: boolean; expected: string; actual: string }>;
}

const VERIFIER_SERVER_PY = `
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import policy, spec

cases_by_id = {c['id']: c for c in spec.build_matrix(platform='web')}
for line in sys.stdin:
  line = line.strip()
  if not line:
    continue
  req = json.loads(line)
  case = cases_by_id.get(req['id'])
  if case is None:
    resp = {'status': 'FAIL', 'details': f"unknown web spec case id: {req['id']}", 'summary': '-', 'checks': []}
  else:
    resolved = spec.resolve(case)
    obs = req['observation']
    evidence = [str(x) for x in (obs.get('gpuEvidence') or [])]
    unsupported = spec.known_unsupported(case)
    judged = policy.judge(case, resolved['expectation'], obs, evidence, unsupported)
    resp = {
      'status': judged['status'],
      'details': judged['details'],
      'note': judged.get('note'),
      'summary': judged['verification'].get('summary', '-'),
      'checks': judged['verification'].get('checks', []),
    }
  sys.stdout.write(json.dumps(resp, ensure_ascii=False) + '\\n')
  sys.stdout.flush()
`;

/**
 * Keeps a single lightweight Python process importing `spec.py` + `policy.py`
 * from `google-ai-edge/mediapipe-samples` so each Playwright spec test is judged
 * immediately against the shared ground-truth verifiers with zero duplicated logic.
 */
export class SpecVerifierClient {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private lines: readline.Interface | null = null;
  private pending: Array<{ resolve: (j: SpecJudgment) => void; reject: (err: Error) => void }> = [];

  private ensureStarted(): void {
    if (this.proc && this.proc.exitCode === null) return;
    const specDir = resolveSpecDir();
    const proc = spawn('python3', ['-c', VERIFIER_SERVER_PY, specDir], {
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const stderrChunks: string[] = [];
    proc.stderr.on('data', (d) => stderrChunks.push(d.toString('utf8')));
    proc.on('exit', (code) => {
      const err = new Error(`Spec verifier process exited (${code}): ${stderrChunks.join('').trim()}`);
      while (this.pending.length > 0) {
        this.pending.shift()!.reject(err);
      }
      this.proc = null;
      this.lines = null;
    });
    const rl = readline.createInterface({ input: proc.stdout });
    rl.on('line', (line) => {
      const next = this.pending.shift();
      if (!next) return;
      try {
        next.resolve(JSON.parse(line) as SpecJudgment);
      } catch (err: any) {
        next.reject(new Error(`Invalid JSON from spec verifier: ${err?.message || err} (${line})`));
      }
    });
    this.proc = proc;
    this.lines = rl;
  }

  judge(id: string, observation: SpecObservationEntry): Promise<SpecJudgment> {
    this.ensureStarted();
    return new Promise((resolve, reject) => {
      this.pending.push({ resolve, reject });
      this.proc!.stdin.write(JSON.stringify({ id, observation }) + '\n');
    });
  }

  async close(): Promise<void> {
    this.lines?.close();
    this.lines = null;
    if (this.proc) {
      this.proc.stdin.end();
      this.proc.kill();
      this.proc = null;
    }
  }
}
