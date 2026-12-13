// A pair worker of src/pair-pool.ts: the plain wasm32 build estimating one pair's two-view
// geometry per message with cw_two_view (native/entry/web.cc), as the mapping worker would.
import createModule from "../wasm/colmap.mjs";
const module = createModule({ print: () => { }, printErr: () => { } });
const images = new Map();
let job = -1;
// Buffers in the module's memory, grown as needed: options + cameras, keypoints, matches, result, inliers.
const buf = { opt: 0, p1: 0, p1n: 0, p2: 0, p2n: 0, m: 0, mn: 0, res: 0, inl: 0, inln: 0 };
self.onmessage = async (ev) => {
    const q = ev.data;
    // Keep the keypoints before any await, so that later messages of the same job find them.
    if (q.job !== job) {
        job = q.job;
        images.clear();
    }
    if (q.img1.xy)
        images.set(q.img1.key, q.img1.xy);
    if (q.img2.xy)
        images.set(q.img2.key, q.img2.xy);
    const reply = { id: q.id };
    try {
        const m = await module;
        const xy1 = images.get(q.img1.key), xy2 = images.get(q.img2.key);
        if (!xy1 || !xy2)
            throw new Error("keypoints missing");
        const grow = (ptr, have, need) => {
            if (need <= have)
                return [ptr, have];
            if (ptr)
                m._free(ptr);
            const p = m._malloc(need);
            if (!p)
                throw new Error("out of memory");
            return [p, need];
        };
        if (!buf.opt) {
            buf.opt = m._malloc(8 * (m._cw_two_view_sizes(0) + 2 * m._cw_two_view_sizes(1)));
            buf.res = m._malloc(8 * m._cw_two_view_sizes(2));
        }
        [buf.p1, buf.p1n] = grow(buf.p1, buf.p1n, 8 * xy1.length);
        [buf.p2, buf.p2n] = grow(buf.p2, buf.p2n, 8 * xy2.length);
        [buf.m, buf.mn] = grow(buf.m, buf.mn, 4 * Math.max(2, q.matches.length));
        [buf.inl, buf.inln] = grow(buf.inl, buf.inln, 4 * Math.max(2, q.matches.length));
        const no = q.options.length;
        m.HEAPF64.set(q.options, buf.opt / 8);
        m.HEAPF64.set(q.cameras, buf.opt / 8 + no);
        m.HEAPF64.set(xy1, buf.p1 / 8);
        m.HEAPF64.set(xy2, buf.p2 / 8);
        m.HEAPU32.set(q.matches, buf.m / 4);
        const ok = m._cw_two_view(q.calibrated ? 1 : 0, buf.opt, buf.opt + 8 * no, buf.p1, xy1.length / 2, buf.p2, xy2.length / 2, buf.m, q.matches.length / 2, buf.res, buf.inl);
        if (ok !== 0)
            throw new Error(m.UTF8ToString(m._cw_error()));
        const result = m.HEAPF64.slice(buf.res / 8, buf.res / 8 + m._cw_two_view_sizes(2));
        reply.result = result;
        reply.inliers = m.HEAPU32.slice(buf.inl / 4, buf.inl / 4 + 2 * result[1]);
    }
    catch (e) {
        reply.error = e instanceof Error ? e.message : String(e);
    }
    self.postMessage(reply, reply.result ? [reply.result.buffer, reply.inliers.buffer] : []);
};
//# sourceMappingURL=pair-worker.js.map