"use strict";

const start = "출발 광장";
const finish = "도착 정원";
const streets = [
  { from: start, to: "돌계단", meters: 55, width: 135, stairs: true },
  { from: "돌계단", to: finish, meters: 55, width: 135, stairs: false },
  { from: start, to: "골목길", meters: 80, width: 110, stairs: false },
  { from: "골목길", to: finish, meters: 75, width: 115, stairs: false },
  { from: start, to: "공원 입구", meters: 110, width: 200, stairs: false },
  { from: "공원 입구", to: "작은 도서관", meters: 56, width: 210, stairs: false },
  { from: "작은 도서관", to: finish, meters: 62, width: 190, stairs: false }
];

function shortestRoute(avoidStairs, wideOnly) {
  const allowed = streets.filter(street =>
    !(avoidStairs && street.stairs) && !(wideOnly && street.width < 150));
  const pending = [{ node: start, distance: 0, legs: [] }];
  const visited = new Set();

  while (pending.length > 0) {
    pending.sort((a, b) => a.distance - b.distance);
    const current = pending.shift();
    if (current.node === finish) return current;
    if (visited.has(current.node)) continue;
    visited.add(current.node);

    for (const street of allowed) {
      if (street.from !== current.node && street.to !== current.node) continue;
      const next = street.from === current.node ? street.to : street.from;
      if (visited.has(next)) continue;
      const leg = { ...street, from: current.node, to: next };
      pending.push({ node: next, distance: current.distance + street.meters,
        legs: [...current.legs, leg] });
    }
  }
  return null;
}

function updateRoute() {
  const route = shortestRoute(document.querySelector("#avoid-stairs").checked,
    document.querySelector("#wide-only").checked);
  const path = document.querySelector("#path");
  const segments = document.querySelector("#segments");
  segments.replaceChildren();

  if (!route) {
    path.textContent = "선택한 조건을 만족하는 경로가 없습니다.";
    return;
  }

  const stops = [start, ...route.legs.map(leg => leg.to)];
  path.textContent = stops.join(" → ") + " · 총 " + route.distance + "m";
  for (const leg of route.legs) {
    const item = document.createElement("li");
    item.textContent = leg.from + " → " + leg.to + " · " + leg.meters + "m, 폭 " +
      leg.width + "cm, " + (leg.stairs ? "계단 있음" : "계단 없음");
    segments.append(item);
  }
}

document.querySelector("#route-form").addEventListener("submit", event => {
  event.preventDefault();
  updateRoute();
});
updateRoute();
