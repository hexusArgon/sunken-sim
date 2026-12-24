// Bundle the app's pages: npm ci && node build.mjs -> ../static/app.js, app.css, index.html
import * as esbuild from "esbuild";
import fs from "fs";
const OUT = "../static";
await esbuild.build({ entryPoints: ["main.tsx"], outfile: `${OUT}/app.js`, bundle: true, minify: true, format: "iife", jsx: "automatic", target: "es2020",
  alias: { "cursor/canvas": "./shared/canvas-shim.jsx" }, define: { "process.env.NODE_ENV": '"production"' }, charset: "utf8", legalComments: "none" });
fs.writeFileSync(`${OUT}/app.css`, fs.readFileSync("shared/style.css", "utf8") + fs.readFileSync("app.css", "utf8"));
fs.writeFileSync(`${OUT}/index.html`, `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sunken City sims</title><link rel="icon" href="/icon.png"><link rel="stylesheet" href="/app.css"></head><body><div id="root"></div><script src="/app.js"></script></body></html>\n`);
fs.copyFileSync("node_modules/@fontsource-variable/cinzel/files/cinzel-latin-wght-normal.woff2", `${OUT}/cinzel.woff2`);
console.log("app.js", fs.statSync(`${OUT}/app.js`).size);
