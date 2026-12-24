"use strict";

// The Python adapter partitions offers into components of at most 24 stops.
// Station masks fit JS bitwise operations. Monetary weights use exact BigInts.
const { createInterface } = require("node:readline");

function solve(rows) {
  const incident = new Map();
  let available = 0;
  for (const [index, mask, units] of rows) {
    const offer = { index, mask, weight: BigInt(units) };
    available |= mask;
    let remaining = mask;
    while (remaining) {
      const bit = remaining & -remaining;
      if (!incident.has(bit)) incident.set(bit, []);
      incident.get(bit).push(offer);
      remaining ^= bit;
    }
  }

  const cache = new Map([[0, { value: 0n, taken: [] }]]);
  function best(free) {
    if (cache.has(free)) return cache.get(free);
    const pivot = free & -free;
    let winner = cache.get(0);
    for (const { index, mask, weight } of incident.get(pivot)) {
      if ((free & mask) !== mask) continue;
      const rest = best(free ^ mask);
      const value = weight + rest.value;
      if (value > winner.value) winner = { value, taken: [index, ...rest.taken] };
    }
    const skip = best(free ^ pivot);
    if (skip.value > winner.value) winner = skip;
    cache.set(free, winner);
    return winner;
  }
  return best(available).taken;
}

const input = createInterface({ input: process.stdin, crlfDelay: Infinity });
input.on("line", line => {
  const indices = JSON.parse(line).flatMap(solve).sort((a, b) => a - b);
  process.stdout.write(JSON.stringify(indices) + "\n");
});
