// A worker of src/glomap-relpose-pool.ts: GLOMAP's wasm32 build estimating one pair's relative
// pose per message with gl_relpose (native/glomap/entry/web.cc), as GLOMAP's own loop would.
import createModule from "../wasm/glomap-jspi.mjs";
const module = createModule({ print: () => { }, printErr: () => { } });
const features = new Map();
let job = -1;
const buf = { cam: 0, p: 0, pn: 0, out: 0 };
self.onmessage = async (ev) => {
    const q = ev.data;
    // Keep the features before any await, so that later messages of the same job find them.
    if (q.job !== job) {
        job = q.job;
        features.clear();
    }
    if (q.img1.xy)
        features.set(q.img1.key, q.img1.xy);
    if (q.img2.xy)
        features.set(q.img2.key, q.img2.xy);
    const reply = { id: q.id };
    try {
        const m = await module;
        const f1 = features.get(q.img1.key), f2 = features.get(q.img2.key);
        if (!f1 || !f2)
            throw new Error("features missing");
        const n = q.matches.length / 2;
        if (!buf.cam) {
            buf.cam = Number(m._malloc(8 * 2 * m._gl_relpose_sizes(0)));
            buf.out = Number(m._malloc(8 * m._gl_relpose_sizes(3)));
        }
        if (buf.pn < 2 * n) {
            if (buf.p)
                m._free(buf.p);
            buf.pn = Math.max(2 * n, 1024);
            buf.p = Number(m._malloc(8 * 2 * buf.pn));
            if (!buf.p)
                throw new Error("out of memory");
        }
        // The matched points, as EstimateRelativePoses gathers them.
        const h = m.HEAPF64, p1 = buf.p / 8, p2 = p1 + buf.pn;
        for (let i = 0; i < n; i++) {
            const a = q.matches[i], b = q.matches[n + i];
            h[p1 + 2 * i] = f1[2 * a];
            h[p1 + 2 * i + 1] = f1[2 * a + 1];
            h[p2 + 2 * i] = f2[2 * b];
            h[p2 + 2 * i + 1] = f2[2 * b + 1];
        }
        h.set(q.cameras, buf.cam / 8);
        m._gl_relpose(buf.cam, buf.p, buf.p + 8 * buf.pn, n, buf.out);
        reply.result = m.HEAPF64.slice(buf.out / 8, buf.out / 8 + m._gl_relpose_sizes(3));
    }
    catch (e) {
        reply.error = e instanceof Error ? e.message : String(e);
    }
    self.postMessage(reply, reply.result ? [reply.result.buffer] : []);
};
//# sourceMappingURL=glomap-relpose-worker.js.map