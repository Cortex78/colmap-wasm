#!/usr/bin/env python3
"""PERF-GS in the browser as one self-contained HTML file.

Usage: build_standalone.py DEMO_DIR OUT.html

Every file the demo serves (page script, modules, workers, the COLMAP and GLOMAP wasm builds the page
picks without cross-origin isolation, the trainer's kernel manifests, the 63 Truck sample photos) is
embedded, gzip-compressed and base64-encoded, in an inert <script type="application/x-vfs"> element.
At start the page turns the modules into blob: URLs (static relative imports rewritten to the blob URLs
of their dependencies, in dependency order), replaces each module's import.meta.url with a URL under
https://perfgs.vfs/, and patches fetch and Worker, in the page and in every worker, so that those URLs
resolve to the embedded files. Works from disk (file://) or from any server; no request leaves the page
except the web font.
"""
import base64
import gzip
import json
import os
import re
import sys

BASE = "https://perfgs.vfs/"
WASM = ["colmap", "colmap64", "colmap-jspi", "colmap64-jspi", "glomap-jspi", "glomap64-jspi"]
# Workers on the threaded and SIMD builds: picked only on explicit request, and the threaded ones need
# a cross-origin isolated page, which a single file cannot have.
SKIP_MODULES = {"vendor/colmap-wasm/dist/worker-simd.js", "vendor/colmap-wasm/dist/worker-simd-mt.js",
                "vendor/colmap-wasm/dist/worker64-simd-mt.js"}
MIME = {".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".png": "image/png", ".txt": "text/plain", ".md": "text/markdown"}

STATIC_FROM = re.compile(r"""(\b(?:import|export)\b[^;'"`]*?\bfrom\s*)(["'])(\.{1,2}/[^"']+)\2""", re.S)
STATIC_BARE = re.compile(r"""(\bimport\s*)(["'])(\.{1,2}/[^"']+)\2""")
DYNAMIC = re.compile(r"""\bimport\(\s*(["'])(\.{1,2}/[^"']+)\1\s*\)""")


def norm(base_dir, spec):
    return os.path.normpath(os.path.join(base_dir, spec)).replace(os.sep, "/")


def rewrite_module(path, text, modules):
    """Static relative imports -> placeholders (with their dependency paths); dynamic ones and
    import.meta.url -> run-time lookups."""
    d = os.path.dirname(path)
    deps = []

    def static(m):
        target = norm(d, m.group(3))
        if target not in modules:
            raise SystemExit(f"{path}: import of {m.group(3)} ({target}) is not embedded")
        if target not in deps:
            deps.append(target)
        return f"{m.group(1)}{m.group(2)}__VFSDEP:{target}__{m.group(2)}"

    text = STATIC_FROM.sub(static, text)
    text = STATIC_BARE.sub(static, text)
    text = DYNAMIC.sub(lambda m: f"import(__VFS.module({json.dumps(norm(d, m.group(2)))}))", text)
    text = text.replace("import.meta.url", json.dumps(BASE + path))
    return text, deps


def order(graph):
    """Dependencies before dependents; a cycle is an error (static imports must be acyclic here)."""
    out, state = [], {}

    def visit(n, stack):
        if state.get(n) == 2:
            return
        if state.get(n) == 1:
            raise SystemExit("import cycle: " + " -> ".join(stack + [n]))
        state[n] = 1
        for m in graph[n]:
            visit(m, stack + [n])
        state[n] = 2
        out.append(n)

    for n in sorted(graph):
        visit(n, [])
    return out


def main(demo, out_path):
    files = {}  # path -> bytes
    def add(rel):
        with open(os.path.join(demo, rel), "rb") as f:
            files[rel] = f.read()

    for root, _, names in os.walk(os.path.join(demo, "src")):
        for n in names:
            if n.endswith(".js"):
                add(os.path.relpath(os.path.join(root, n), demo).replace(os.sep, "/"))
    for n in sorted(os.listdir(os.path.join(demo, "vendor/colmap-wasm/dist"))):
        rel = "vendor/colmap-wasm/dist/" + n
        if n.endswith(".js") and rel not in SKIP_MODULES:
            add(rel)
    for w in WASM:
        add(f"vendor/colmap-wasm/wasm/{w}.js")
        add(f"vendor/colmap-wasm/wasm/{w}.wasm")
    for n in sorted(os.listdir(os.path.join(demo, "build"))):
        if n.endswith(".json"):
            add("build/" + n)
    for n in sorted(os.listdir(os.path.join(demo, "samples/truck"))):
        add("samples/truck/" + n)
    for n in ["BUILD.txt", "LICENSE.txt", "THIRD_PARTY_NOTICES.md"]:
        add("vendor/colmap-wasm/" + n)

    page = open(os.path.join(demo, "index.html"), encoding="utf-8").read()
    # The page's module script becomes a module at the folder root; coi.js (a service worker for
    # cross-origin isolation) has no place in a single file.
    page = page.replace('<script src="coi.js"></script>\n', "")
    m = re.search(r'<script type="module">\n(.*?)</script>', page, re.S)
    inline = m.group(1).replace("location.href", json.dumps(BASE + "index.html"))
    page = page[:m.start()] + "@@VFS@@" + page[m.end():]

    modules = {p for p in files if p.endswith(".js")}
    modules.add("index.module.js")
    texts, graph = {}, {}
    for p in sorted(modules):
        src = inline if p == "index.module.js" else files[p].decode("utf-8")
        texts[p], graph[p] = rewrite_module(p, src, modules)
    seq = order(graph)

    blocks = []
    def block(path, data, mime, lazy):
        z = not mime.startswith("image/")
        payload = gzip.compress(data, 9, mtime=0) if z else data
        b64 = base64.b64encode(payload).decode("ascii")
        attrs = f'data-p="{path}" data-t="{mime}"' + (' data-z="1"' if z else "") + (' data-lazy="1"' if lazy else "")
        blocks.append(f'<script type="application/x-vfs" {attrs}>{b64}</script>')

    for p in seq:
        block(p, texts[p].encode("utf-8"), "text/javascript", False)
    for p, data in sorted(files.items()):
        if p in modules:
            continue
        ext = os.path.splitext(p)[1].lower()
        lazy = p.startswith("samples/") or p.endswith((".txt", ".md"))
        block(p, data, MIME.get(ext, "application/octet-stream"), lazy)

    graph_js = json.dumps({p: graph[p] for p in seq})
    boot = BOOT.replace("@@BASE@@", json.dumps(BASE)).replace("@@GRAPH@@", graph_js).replace("@@ORDER@@", json.dumps(seq))
    page = page.replace("@@VFS@@", "\n".join(blocks) + "\n<script>\n" + boot + "\n</script>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{out_path}: {os.path.getsize(out_path) / 1e6:.1f} MB, {len(seq)} modules, {len(files) - len(modules) + 1} other files")


# The page's start-up: decode the embedded files, make the modules, patch fetch and Worker, run.
BOOT = r"""
(async () => {
  const BASE = @@BASE@@, GRAPH = @@GRAPH@@, ORDER = @@ORDER@@;
  const nativeFetch = self.fetch.bind(self);
  const els = new Map([...document.querySelectorAll('script[type="application/x-vfs"]')].map(e => [e.dataset.p, e]));
  const bytes = async e => {
    const b64 = e.textContent;
    let u8 = Uint8Array.fromBase64 ? Uint8Array.fromBase64(b64)
      : new Uint8Array(await (await nativeFetch('data:application/octet-stream;base64,' + b64)).arrayBuffer());
    if (e.dataset.z) u8 = new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    return u8;
  };
  const say = t => { const m = document.getElementById('msg'); if (m) m.textContent = t; };
  if (document.readyState === 'loading') await new Promise(r => document.addEventListener('DOMContentLoaded', r, { once: true }));
  try {
    say('Unpacking the page…');
    // Modules, dependencies first: each static relative import becomes its dependency's blob URL.
    const M = {}, text = new TextDecoder();
    const sources = await Promise.all(ORDER.map(p => bytes(els.get(p)).then(b => text.decode(b))));
    ORDER.forEach((p, i) => {
      let s = sources[i];
      for (const d of GRAPH[p]) s = s.split('__VFSDEP:' + d + '__').join(M[d]);
      M[p] = URL.createObjectURL(new Blob([s], { type: 'text/javascript' }));
    });
    // Files the workers fetch (wasm, kernel manifests): blob URLs now. Photos and notices: on first use.
    const A = {}, lazy = new Map();
    await Promise.all([...els].filter(([p, e]) => !(p in M) && !e.dataset.lazy).map(async ([p, e]) => {
      A[p] = URL.createObjectURL(new Blob([await bytes(e)], { type: e.dataset.t }));
    }));
    const lazyBlob = p => {
      const e = els.get(p);
      if (!e || p in M || p in A) return null;
      if (!lazy.has(p)) lazy.set(p, bytes(e).then(b => new Blob([b], { type: e.dataset.t })));
      return lazy.get(p);
    };
    // The same patch runs in the page and, through a prelude module, in every worker.
    const install = (g, BASE, M, A, lazyBlob, prelude) => {
      const path = u => decodeURIComponent(u.slice(BASE.length).split(/[?#]/)[0]);
      const href = x => typeof x === 'string' ? x : x instanceof URL ? x.href : x && typeof x.url === 'string' ? x.url : String(x);
      const nf = g.fetch.bind(g);
      g.__VFS = { module: p => M[p] ?? (() => { throw new Error('vfs: no module ' + p); })() };
      g.fetch = function (input, init) {
        const u = href(input);
        if (u.startsWith(BASE)) {
          const p = path(u);
          if (A[p]) return nf(A[p]);
          if (M[p]) return nf(M[p]);
          const b = lazyBlob && lazyBlob(p);
          if (b) return b.then(blob => new Response(blob, { headers: { 'Content-Type': blob.type } }));
          return Promise.resolve(new Response('not in this page: ' + p, { status: 404, statusText: 'Not Found' }));
        }
        return nf(input, init);
      };
      const NW = g.Worker;
      if (NW) {
        const wrapped = {};
        g.Worker = class extends NW {
          constructor(url, opts) {
            const u = href(url);
            if (!u.startsWith(BASE)) { super(url, opts); return; }
            const p = path(u);
            if (!M[p]) throw new Error('vfs: no worker module ' + p);
            wrapped[p] ??= URL.createObjectURL(new Blob([`import ${JSON.stringify(prelude())};\nimport ${JSON.stringify(M[p])};\n`], { type: 'text/javascript' }));
            super(wrapped[p], { ...(opts || {}), type: 'module' });
          }
        };
      }
    };
    const preludeSrc = `const install = ${install.toString()};\n` +
      `install(self, ${JSON.stringify(BASE)}, ${JSON.stringify(M)}, ${JSON.stringify(A)}, null, () => import.meta.url);\n`;
    const PRELUDE = URL.createObjectURL(new Blob([preludeSrc], { type: 'text/javascript' }));
    install(self, BASE, M, A, lazyBlob, () => PRELUDE);
    // Links to the embedded notices.
    for (const a of document.querySelectorAll('a[href]')) {
      const p = a.getAttribute('href');
      if (els.has(p)) a.addEventListener('click', async ev => { ev.preventDefault(); const b = await lazyBlob(p); window.open(URL.createObjectURL(b), '_blank'); });
    }
    say('');
    await import(M['index.module.js']);
  } catch (err) {
    say('This page could not start: ' + (err && err.message || err));
    console.error(err);
  }
})();
"""

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
