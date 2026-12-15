// Runs sim.cjs on the scenarios in data.json and compares with the traces the Python code produced.
const fs = require('fs');
const path = require('path');
const sim = require('./sim.cjs');
const data = JSON.parse(fs.readFileSync(path.join(__dirname, 'data.json'), 'utf-8'));

let worst = 0, checks = 0, failures = [];
function compare(label, js, py) {
  for (const k of Object.keys(py)) {
    const a = js[k], b = py[k];
    if (b && typeof b === 'object' && !Array.isArray(b)) { compare(label + '.' + k, a, b); continue; }
    if (!Array.isArray(b)) continue;
    if (a.length !== b.length) { failures.push(label + '.' + k + ': length ' + a.length + ' vs ' + b.length); continue; }
    for (let i = 0; i < b.length; i++) {
      const x = typeof a[i] === 'boolean' ? +a[i] : a[i], y = typeof b[i] === 'boolean' ? +b[i] : b[i];
      const d = Math.abs(x - y); checks++;
      if (d > worst) worst = d;
      if (d > 1e-6) { failures.push(label + '.' + k + '[' + i + ']: ' + x + ' vs ' + y); break; }
    }
  }
}
for (const [name, sc] of Object.entries(data.chem_scenarios)) compare('chem.' + name, sim.runScenario(data, sc), sc.python);
for (const [name, sc] of Object.entries(data.iris_scenarios)) compare('iris.' + name, sim.runIrisScenario(data, sc), sc.python);
if (failures.length) { console.error('PARITY FAILURES:\n' + failures.slice(0, 10).join('\n')); process.exit(1); }
console.log('parity ok: ' + checks + ' series compared, worst difference ' + worst.toExponential(2));
