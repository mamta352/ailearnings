const test   = require('node:test');
const assert = require('node:assert');
const fs     = require('fs');
const os     = require('os');
const path   = require('path');
const { spawnSync } = require('child_process');
const { runnerEnv } = require('../scripts/verify-code');

const RUNNER = path.join(__dirname, '../scripts/lib/verify_runner.py');

test('post code runs without the caller environment secrets', () => {
  const env = runnerEnv({ PATH: '/bin', HOME: '/h', OPENAI_API_KEY: 'sk-x', AWS_SECRET_ACCESS_KEY: 'y', LANG: 'C' });
  assert.deepStrictEqual(env, { PATH: '/bin', HOME: '/h', LANG: 'C' });
});

test('a stub keeps its time limit after calling prelude', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'stub-'));
  const stub = path.join(dir, 'post.py');
  fs.writeFileSync(stub, 'prelude("other", 1)\nimport time\ntime.sleep(30)\n');
  const req = { slug: 'post', blocks: [], stub, timeout: 1, posts: { other: [{ line: 1, code: 'x = 1', skip: null }] } };
  const run = spawnSync('python3', [RUNNER], { input: JSON.stringify(req), encoding: 'utf8', timeout: 20000, env: runnerEnv() });
  assert.strictEqual(run.error, undefined, 'runner hung past its own time limit');
  const out = JSON.parse(run.stdout.trim().split('\n').pop());
  assert.match(out.fatal, /stub failed: .*exceeded 1s/);
});
