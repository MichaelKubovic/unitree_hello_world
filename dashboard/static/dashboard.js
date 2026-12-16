"use strict";
const byId = id => document.getElementById(id);
const fmt = value => value == null ? "—" : value.toFixed(3);
const age = ms => ms == null ? "waiting" : ms < 1000 ? ms+" ms ago" : (ms/1000).toFixed(1)+" s ago";
const cell = (parent, tag, value) => {
  const node = document.createElement(tag);
  node.textContent = value;
  parent.append(node);
  return node;
};
const camera = byId("camera");
let opened = 0;
function connectCamera() {
  opened = Date.now();
  camera.src = "/camera.mjpg?t="+opened;
}
connectCamera();
function render(data) {
  const s = data.state, c = data.camera;
  const fresh = s.age_ms !== null && s.age_ms < 1000;
  document.body.classList.toggle("old", !fresh);
  byId("status").classList.toggle("warn", !fresh);
  const label = s.age_ms === null ? "Waiting" : fresh ? "Live" : "Stale";
  byId("status").textContent = [label, data.interface, data.topic, "Last sample "+age(s.age_ms), "Tick "+(s.tick ?? "—")].join("  ·  ");
  byId("frames").textContent = (c.error || (c.age_ms == null ? "Waiting for camera" : c.age_ms < 2000 ? "Live frame" : "Stale frame"))+"  ·  "+age(c.age_ms);
  if ((c.age_ms === null || c.age_ms > 3000) && Date.now()-opened > 6500) connectCamera();
  const rows = document.createDocumentFragment();
  let group;
  for (const j of s.joints) {
    if (group !== j.group) {
      group = j.group;
      const row = cell(rows,"tr","");
      row.className = "group";
      cell(row,"th",group).colSpan = 5;
    }
    const row = cell(rows,"tr","");
    for (const v of [j.slot+" · "+j.name,fmt(j.q),fmt(j.dq),...j.temperature]) cell(row,"td",v);
  }
  byId("joints").replaceChildren(rows);
  const imu = document.createDocumentFragment();
  if (s.imu) {
    for (const [key,label,axes] of [
      ["rpy","Orientation · rad",["Roll","Pitch","Yaw"]],
      ["gyroscope","Gyroscope · rad/s",["X","Y","Z"]],
      ["accelerometer","Acceleration · m/s²",["X","Y","Z"]],
      ["quaternion","Quaternion",["W","X","Y","Z"]]]) {
      cell(imu,"dt",label);
      cell(imu,"dd",axes.map((a,i)=>a+" "+fmt(s.imu[key][i])).join("   "));
    }
    cell(imu,"dt","IMU temperature");
    cell(imu,"dd",s.imu.temperature+" °C");
  }
  byId("imu").replaceChildren(imu);
}
async function poll() {
  const controller = new AbortController();
  const timer = setTimeout(()=>controller.abort(),2000);
  try {
    const response = await fetch("/api/state",{signal:controller.signal});
    if (!response.ok) throw Error();
    render(await response.json());
  } catch {
    byId("status").textContent = "Local backend disconnected · last readings retained";
    byId("status").classList.add("warn");
    document.body.classList.add("old");
    byId("frames").textContent = "Camera connection unknown";
  } finally { clearTimeout(timer); setTimeout(poll,250); }
}
poll();
