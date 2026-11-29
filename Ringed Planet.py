

import moderngl, time
import numpy as np
import pygame as pg

pg.mixer.pre_init(44100, -16, 2, 512); pg.init()
rate, dur, rng = 44100, 14.0, np.random.default_rng(7)
t = np.linspace(0, dur, int(rate * dur), dtype=np.float32)
env = np.minimum(1.0, t / 1.1) * np.minimum(1.0, (dur - t) / 1.1)
p1 = np.cumsum(2 * np.pi * (230 + 65 * np.sin(t * 0.55 + 0.6 * np.sin(t * 0.3))) / rate)
p2 = np.cumsum(2 * np.pi * (345 + 85 * np.cos(t * 0.42 - 0.5 * np.cos(t * 0.25))) / rate)
wind = np.convolve(rng.uniform(-1, 1, len(t)), np.sin(np.linspace(0, np.pi, 55)) * np.cos(np.linspace(0, 4.5 * np.pi, 55)), "same")
pcm = np.clip(29500 * env * (0.26 * np.sin(p1) * (0.5 + 0.5 * np.sin(t * 0.7)) + 0.20 * np.sin(p2) * (0.5 + 0.5 * np.cos(t * 0.6)) + 0.28 * wind), -32767, 32767)
snd = pg.sndarray.make_sound(np.column_stack([pcm.astype(np.int16)] * 2))

pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 3)
pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 3)
pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
W, H = pg.display.Info().current_w, pg.display.Info().current_h
pg.display.set_mode((W, H), pg.OPENGL | pg.DOUBLEBUF | pg.NOFRAME); pg.mouse.set_visible(False)
ctx = moderngl.create_context(); ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE

prog = ctx.program(
    vertex_shader="""#version 330
    in vec4 in_orb, in_drf, in_col; uniform float u_t, u_e, u_asp; out vec3 v_c; out float v_a;
    void main() {
        float k = in_orb.x, r = in_orb.y, y0 = in_orb.z, a = in_orb.w + u_t * (k < 0.5 ? 0.85 : 1.65 / sqrt(max(r, 0.5)));
        vec3 p3 = (k > 1.5) ? vec3(in_drf.xy * 1.8, -1.0) : vec3(r * cos(a), y0, r * sin(a));
        float tl = 0.42; vec3 p_t = vec3(p3.x, p3.y * cos(tl) - p3.z * sin(tl), p3.y * sin(tl) + p3.z * cos(tl));
        float ca = -0.32 - 0.03 * sin(u_t * 0.25);
        vec2 tg = vec2(p_t.x * cos(ca) - p_t.y * sin(ca), p_t.x * sin(ca) + p_t.y * cos(ca)) * 0.34;
        bool oc = (k > 0.5 && k < 1.5 && u_e > 0.45 && p_t.z < 0.0 && length(p_t.xy) < 0.96);
        vec2 wnd = in_drf.xy + in_drf.zw * u_t * 0.035 + 0.03 * vec2(sin(u_t + a), cos(u_t * 0.9 + a));
        vec2 pos = (k > 1.5) ? in_drf.xy : mix(wnd, tg, u_e);
        gl_Position = oc ? vec4(9.0) : vec4(pos.x / u_asp, pos.y, 0.0, 1.0);
        gl_PointSize = (k > 1.5) ? 2.2 : mix(4.2, in_col.z, u_e);
        float shd = (k < 0.5) ? mix(1.0, clamp(0.18 + 0.95 * dot(normalize(p_t), normalize(vec3(-0.55, 0.35, 0.75))), 0.12, 1.25), u_e) : 1.0;
        v_c = vec3(in_col.x, in_col.y, k > 1.5 ? in_col.x : in_col.x * 0.62 + (k > 0.5 ? 0.22 : 0.0)) * shd;
        v_a = (k > 1.5) ? 0.55 : mix(0.65, 0.28, u_e);
    }""",
    fragment_shader="#version 330\nin vec3 v_c;in float v_a;out vec4 f;void main(){vec2 p=gl_PointCoord-.5;float g=exp(-dot(p,p)*11.);f=vec4(v_c*g,g*v_a);}",
)

N = 120000; N_s, N_r = 45000, 74500
phi = np.arccos(1.0 - 2.0 * rng.random(N_s))
r_ring = 1.32 + (rng.random(N_r) ** 1.15) * 1.18
r_ring = np.where((r_ring > 1.80) & (r_ring < 1.91), r_ring + 0.14, r_ring)
k = np.concatenate([np.zeros(N_s), np.ones(N_r), np.full(500, 2.0)])
rad = np.concatenate([0.96 * np.sin(phi), r_ring, np.ones(500)])
y0 = np.concatenate([0.96 * np.cos(phi), np.zeros(N_r + 500)])
band = 0.5 + 0.5 * np.sin(np.cos(phi) * 18.0)
col = np.column_stack([
    np.concatenate([0.72 + 0.28 * band, np.where(r_ring < 1.80, 0.96, 0.72), rng.uniform(0.6, 1.0, 500)]),
    np.concatenate([0.48 + 0.44 * band, np.where(r_ring < 1.80, 0.86, 0.78), rng.uniform(0.6, 1.0, 500)]),
    np.concatenate([np.full(N_s, 3.8), np.full(N_r, 2.8), np.full(500, 2.2)]),
]).astype(np.float32)
orb = np.column_stack([k, rad, y0, rng.uniform(0, 6.283, N)]).astype(np.float32)
drf = np.column_stack([rng.uniform(-1.6, 1.6, N), rng.uniform(-1.0, 1.0, N), rng.uniform(-1.0, 1.0, N), rng.uniform(-1.0, 1.0, N)]).astype(np.float32)
vao = ctx.vertex_array(prog, [(ctx.buffer(orb), "4f", "in_orb"), (ctx.buffer(drf), "4f", "in_drf"), (ctx.buffer(col), "3f", "in_col")])

ctx.clear(0, 0, 0, 1); pg.display.flip(); time.sleep(2)
snd.play(); start, clock = time.time(), pg.time.Clock(); prog["u_asp"].value = W / H
while (el := time.time() - start) < dur:
    if any(e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE for e in pg.event.get()): break
    p = min(1.0, el / 6.5); prog["u_t"].value = el; prog["u_e"].value = p * p * (3.0 - 2.0 * p)
    ctx.clear(0, 0, 0, 1); vao.render(moderngl.POINTS); pg.display.flip(); clock.tick(60)
pg.quit()