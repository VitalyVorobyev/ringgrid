// Called by parity.py: node parity.mts <folder with the inputs>
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { initSync, RinggridDetector } from '../../../crates/ringgrid-wasm/pkg/ringgrid_wasm.js';

const dir = process.argv[2];
const read = (file: string): string => readFileSync(join(dir, file), 'utf8');
const wasm = new URL('../../../crates/ringgrid-wasm/pkg/ringgrid_wasm_bg.wasm', import.meta.url);
initSync({ module: readFileSync(wasm) });
const detector = RinggridDetector.with_config(read('target.json'), read('config.json'));
const bytes = new Uint8Array(readFileSync(join(dir, 'sample.gray')));
const side = Math.sqrt(bytes.length);
writeFileSync(join(dir, 'wasm.json'), detector.detect(bytes, side, side));
detector.free();
