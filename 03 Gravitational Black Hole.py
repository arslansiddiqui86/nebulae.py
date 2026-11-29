import moderngl, time
import numpy as np
import pygame as pg

pg.mixer.pre_init(44100, -16, 2, 512); pg.init()
rate, dur, rng = 44100, 14.0, np.random.default_rng(7)
t = np.linspace(0, dur, int(rate * dur), dtype=np.float32)
env = np.minimum(1.0, t) * np.minimum(1.0, dur - t)
pull = np.minimum(1.0, t / 4.8)
p1 = np.cumsum(2 * np.pi * (82.4 + 8 * np.sin(t * 0.5) + 14 * pull) / rate)
p2 = np.cumsum(2 * np.pi * (123.5 + 12 * np.cos(t * 0.4) + 18 * pull) / rate)
rmb = np.convolve(rng.uniform(-1, 1, len(t)), np.ones(45) / 45, "same")
sig = (0.75 + 0.25 * np.sin(t * 1.2)) * (0.55 * np.sin(p1) + 0.45 * np.sin(p2))
pcm = np.clip(30500 * env * (sig + (0.32 + 0.28 * pull) * rmb), -32767, 32767)
snd = pg.sndarray.make_sound(np.column_stack([pcm.astype(np.int16)] * 2))

pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 3)
pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 3)
pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
W, H = pg.display.Info().current_w, pg.display.Info().current_h
pg.display.set_mode((W, H), pg.OPENGL | pg.DOUBLEBUF | pg.NOFRAME)
pg.mouse.set_visible(False)
ctx = moderngl.create_context(); ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)

bg = ctx.program(
    vertex_shader="#version 330\nin vec2 p;void main(){gl_Position=vec4(p,0,1);}",
    fragment_shader="""#version 330
    uniform vec2 u_res; uniform float u_t, u_e; out vec4 f_col;
    float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5);}
    float ns(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
        return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
    float fbm(vec2 p){float v=0.,a=.5;for(int i=0;i<5;i++){v+=a*ns(p);p*=2.03;a*=.5;}return v;}
    void main(){
        vec2 uv=(gl_FragCoord.xy-.5*u_res)/u_res.y;
        float neb=fbm(uv*3.0+vec2(1.4,-.8))*fbm(uv*5.2-vec2(.6,1.2));
        vec3 col=vec3(.07,.06,.055)*smoothstep(.12,.55,neb)*smoothstep(1.1,.2,length(uv));
        float s=h(floor(gl_FragCoord.xy/2.5));
        if(s>.9965)col+=mix(vec3(.75,.85,1.),vec3(1.,.85,.65),fract(s*71.))*pow((s-.9965)/.0035,1.4);
        float ca=.27-.03*sin(u_t*.3); vec2 p=mat2(cos(ca),-sin(ca),sin(ca),cos(ca))*uv*3.35;
        float rad=length(p), bh=smoothstep(.88,.82,rad);
        float pr=exp(-abs(rad-.905)*65.)*(.35+.65*smoothstep(-.25,.35,p.y));
        vec2 dp=vec2(p.x,p.y*5.2+.75); float dr=length(dp), da=atan(dp.y,dp.x)+dr*2.4+u_t*.9;
        float turb=fbm(vec2(dr*3.8-u_t*.45+cos(da)*1.3,sin(da)*1.3+dr*1.6));
        float disk=smoothstep(.86,1.16,dr)*smoothstep(3.25,1.20,dr)*(.42+.68*turb);
        disk*=mix(1.-bh,1.,smoothstep(-.12,.12,dp.y));
        float ha=atan(p.y,p.x)+u_t*.55;
        float ht=fbm(vec2(rad*5.2-u_t*.35+cos(ha)*1.2,sin(ha)*1.2));
        float top=smoothstep(.90,1.08,rad)*smoothstep(1.92,1.12,rad)*smoothstep(-.10,.28,p.y)*(.48+.62*ht)*(1.-bh);
        float bot=smoothstep(.91,1.06,rad)*smoothstep(1.64,1.10,rad)*smoothstep(-.34,-.58,p.y)*(.36+.52*ht)*(1.-bh);
        float lum=(disk*.92+top*.85+bot*.48)*clamp(1.08-.32*(p.x/max(rad,.25)),.60,1.42)*u_e;
        lum=lum/(1.+lum*.45);
        vec3 pal=mix(mix(vec3(.24,.06,.01),vec3(.92,.40,.10),clamp(lum*1.1,0.,1.)),vec3(1.,.92,.80),clamp((lum-.55)*1.8,0.,1.));
        col=(col*(1.-bh)+pal*lum*1.25+vec3(1.,.90,.75)*pr*.85*u_e)*u_e;
        f_col=vec4(pow(max(col,0.),vec3(.92)),1.);
    }""",
)

pts = ctx.program(
    vertex_shader="""#version 330
    in vec4 in_d; uniform float u_t, u_e, u_asp; out float v_a;
    void main(){float a=in_d.z+u_t*1.8,r=in_d.w;
        vec2 pos=mix(in_d.xy+vec2(sin(u_t+a),cos(u_t*.9+a))*.04,vec2(r*cos(a),r*sin(a)*.22-.04)*.42,u_e);
        gl_Position=vec4(pos.x/u_asp,pos.y,0,1); gl_PointSize=mix(3.,1.2,u_e); v_a=1.-u_e*.85;}""",
    fragment_shader="#version 330\nin float v_a;out vec4 f;void main(){f=vec4(1.,.82,.55,v_a*.55);}",
)

quad = ctx.vertex_array(bg, [(ctx.buffer(np.array([-1,-1,1,-1,-1,1,1,1],dtype=np.float32)), "2f", "p")])
pdata = np.column_stack([rng.uniform(-1.5,1.5,9000), rng.uniform(-1.,1.,9000), rng.uniform(0,6.28,9000), 1.05+(rng.random(9000)**1.6)*2.4]).astype(np.float32)
pvao = ctx.vertex_array(pts, [(ctx.buffer(pdata), "4f", "in_d")])

ctx.clear(0,0,0,1); pg.display.flip(); time.sleep(2)
snd.play(); start, clock = time.time(), pg.time.Clock(); bg["u_res"].value = (W, H); pts["u_asp"].value = W / H

while (el := time.time() - start) < dur:
    if any(e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE for e in pg.event.get()): break
    p = min(1.0, el / 4.8); bg["u_t"].value = pts["u_t"].value = el; bg["u_e"].value = pts["u_e"].value = p*p*(3.-2.*p)
    ctx.clear(0,0,0,1); ctx.blend_func = moderngl.ONE, moderngl.ZERO; quad.render(moderngl.TRIANGLE_STRIP)
    ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE; pvao.render(moderngl.POINTS); pg.display.flip(); clock.tick(60)

pg.quit()