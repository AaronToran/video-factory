// Loaded into every Node process and worker of a render (node --require, which also covers workers started from a string).
// The scene HTML is untrusted, and HyperFrames can fetch URLs and fonts named in it from Node, outside Chrome.
// This refuses every outgoing connection except to servers which this same render opened on loopback.
const { existsSync, mkdirSync, writeFileSync } = require("node:fs");
const { syncBuiltinESMExports } = require("node:module");
const { join } = require("node:path");
const net = require("node:net");
const dns = require("node:dns");
const dgram = require("node:dgram");

const portsDir = process.env.VF_GUARD_PORTS;
if (!portsDir) throw new Error("VF_GUARD_PORTS is not set");
mkdirSync(portsDir, { recursive: true });

const LOOPBACK = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
const refused = (what) =>
  Object.assign(new Error(`network access is off during a render: ${what}`), { code: "ECONNREFUSED" });

const emit = net.Server.prototype.emit;
net.Server.prototype.emit = function (event, ...args) {
  if (event === "listening") {
    const address = this.address();
    if (address && typeof address === "object") writeFileSync(join(portsDir, String(address.port)), "");
  }
  return emit.call(this, event, ...args);
};

const connect = net.Socket.prototype.connect;
net.Socket.prototype.connect = function (...args) {
  // Node passes either (options), (port, host), (path) or one pre-normalised array.
  const list = Array.isArray(args[0]) ? args[0] : args;
  const first = list[0];
  const options = first && typeof first === "object" ? first : null;
  const path = options ? options.path : typeof first === "string" && !/^\d+$/.test(first) ? first : undefined;
  const port = options ? options.port : first;
  const host = (options ? options.host : typeof list[1] === "string" ? list[1] : undefined) ?? "localhost";
  const local = path !== undefined && port === undefined;
  if (local || (LOOPBACK.has(String(host)) && existsSync(join(portsDir, String(Number(port)))))) {
    return connect.apply(this, args);
  }
  process.nextTick(() => this.destroy(refused(`${host}:${port}`)));
  return this;
};

const lookup = dns.lookup;
dns.lookup = function (host, options, callback) {
  if (LOOPBACK.has(String(host)) || net.isIP(String(host))) return lookup.apply(this, arguments);
  const done = typeof options === "function" ? options : callback;
  process.nextTick(done, refused(host));
};
const lookupAsync = dns.promises.lookup;
dns.promises.lookup = async (host, options) => {
  if (LOOPBACK.has(String(host)) || net.isIP(String(host))) return lookupAsync(host, options);
  throw refused(host);
};
for (const owner of [dns, dns.promises, dns.Resolver.prototype, dns.promises.Resolver.prototype]) {
  for (const name of Object.getOwnPropertyNames(owner)) {
    if (!/^(resolve|reverse$|lookupService$)/.test(name)) continue;
    owner[name] = (...args) => {
      const done = args.at(-1);
      if (typeof done !== "function") return Promise.reject(refused("DNS"));
      process.nextTick(done, refused("DNS"));
    };
  }
}
dgram.Socket.prototype.send = function () {
  throw refused("UDP");
};
dgram.Socket.prototype.connect = function () {
  throw refused("UDP");
};
syncBuiltinESMExports();
