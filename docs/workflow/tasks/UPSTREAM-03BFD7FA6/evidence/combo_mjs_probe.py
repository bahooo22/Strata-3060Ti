#!/usr/bin/env python3
"""combo_mjs_probe: пишет kv-пробник в три combo-дерева и запускает его node:test
(дочерний процесс = штатный ESM-резолвер, в отличие от песочницы node_repl)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOTS = {
    "upstream-only": Path("E:/tmp/combo-mjs/upstream-only"),
    "ours-only": Path("E:/tmp/combo-mjs/ours-only"),
    "hybrid": Path("E:/tmp/combo-mjs/hybrid"),
}
PROBE_REL = "app/host/tests/zz-kv-policy-probe.test.mjs"
NODE = "E:/tmp/combo-mjs/node.cmd"

PROBE = """import test from 'node:test';
import { readFileSync, writeFileSync } from 'node:fs';
import { nativeFixture } from './helpers/native-fixture.mjs';

test('kv-policy probe', async () => {
  const f = nativeFixture();
  const p = f.repo + '/strata-iq2_xs.json';
  const line = (...parts) => process.stdout.write('PROBE ' + parts.join(' ') + '\\n');
  try {
    const cfg = JSON.parse(readFileSync(p, 'utf8'));
    cfg.kv_policy = { dtype: 'q8_0', above: 'refuse' };
    writeFileSync(p, JSON.stringify(cfg));
    await f.control.refresh(true);
    const s = f.control.settings('iq2_xs');
    const show = 'kv_policy' in s.values ? String(s.values.kv_policy) : '<no-field>';
    let wrote, nulled;
    try {
      f.control.save('iq2_xs', { base: s.values, values: { ...s.values, kv_policy: 'fp16' } });
      wrote = JSON.stringify(JSON.parse(readFileSync(p, 'utf8')).kv_policy);
    } catch (e) { wrote = 'throw:' + e.message.slice(0, 40); }
    const s2 = f.control.settings('iq2_xs');
    try {
      f.control.save('iq2_xs', { base: s2.values, values: { ...s2.values, kv_policy: null } });
      nulled = JSON.stringify(JSON.parse(readFileSync(p, 'utf8')).kv_policy);
    } catch (e) { nulled = 'throw:' + e.message.slice(0, 40); }
    line('show=' + show, 'fp16=' + wrote, 'null=' + nulled);
  } finally {
    await f.cleanup();
  }
});
"""


def main() -> int:
    for name, root in ROOTS.items():
        (root / PROBE_REL).write_text(PROBE, encoding="utf-8")
    runner = """
const t = await import('node:test');
for (const key of %s) {
  const base = 'E:/tmp/combo-mjs/' + key;
  const stream = t.run({ files: [base + '/app/host/tests/zz-kv-policy-probe.test.mjs'], timeout: 60000 });
  for await (const ev of stream) {
    if (ev.type === 'test:stdout' || ev.type === 'test:stderr') process.stdout.write(key + ' | ' + String(ev.data.message).trim() + '\\n');
    if (ev.type === 'test:fail') process.stdout.write(key + ' | FAIL ' + String(ev.data.error?.message).slice(0, 120) + '\\n');
  }
}
""" % json.dumps(list(ROOTS))
    Path("E:/tmp/combo-mjs/probe.mjs").write_text(runner, encoding="utf-8")
    print("probe files written; runner E:/tmp/combo-mjs/probe.mjs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
