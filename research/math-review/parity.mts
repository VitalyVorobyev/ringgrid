import { readFileSync, writeFileSync } from 'node:fs';
import { initSync, RinggridDetector } from '../../crates/ringgrid-wasm/pkg/ringgrid_wasm.js';

const dir = '../../tools/out/math-review/';
const read = (file: string): string => readFileSync(dir + file, 'utf8');
initSync({module: readFileSync('../../crates/ringgrid-wasm/pkg/ringgrid_wasm_bg.wasm')});
const detector = RinggridDetector.with_config(read('target.json'),read('config.json'));
const bytes = new Uint8Array(readFileSync(dir + 'sample.gray'));
const side = Math.sqrt(bytes.length);
writeFileSync(dir + 'wasm.json', detector.detect(bytes, side, side));
detector.free();
