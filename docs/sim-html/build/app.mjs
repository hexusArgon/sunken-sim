// Bundle the desktop app's pages: node app.mjs -> app/static/app.js, app.css, index.html
import * as esbuild from "esbuild";
import fs from "fs";
const UI = "../../../app/ui", OUT = "../../../app/static";
await esbuild.build({ entryPoints: [`${UI}/main.tsx`], outfile: `${OUT}/app.js`, bundle: true, minify: true, format: "iife", jsx: "automatic", target: "es2020",
  alias: { "cursor/canvas": "./canvas-shim.jsx" }, define: { "process.env.NODE_ENV": '"production"' }, nodePaths: ["node_modules"], charset: "utf8", legalComments: "none" });
fs.writeFileSync(`${OUT}/app.css`, fs.readFileSync("style.css", "utf8") + fs.readFileSync(`${UI}/app.css`, "utf8"));
fs.writeFileSync(`${OUT}/index.html`, `<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sunken City sims</title><link rel="icon" href="/icon.png"><link rel="stylesheet" href="/app.css"></head><body><div id="root"></div><script src="/app.js"></script></body></html>\n`);
console.log("app.js", fs.statSync(`${OUT}/app.js`).size);
