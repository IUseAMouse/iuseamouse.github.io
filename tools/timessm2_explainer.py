"""TimeSSM-2 for the site: the shadows of Plato's cave (one phenomenon, many sampling rates, a state read every
delta), how one trunk reads the rows of an item (a target reads its covariates at every layer), a real forecast of
TimeSSM-2 with and without its covariates (anim2_data.py, Nord Pool prices), and the scores on four benchmarks.
    manim -qh timessm2_explainer.py Explainer2"""
import json
import os
from pathlib import Path

import numpy as np
from manim import *
from manim.animation.animation import prepare_animation

INK, PAPER, AMBER, MUTED, FAINT, LINE = "#0f1422", "#f3f1ea", "#ffb23e", "#a3a9b9", "#7f8594", "#2a3248"
TEAL = "#6fc3c9"        # rows known ahead (covariates)
FONT = "Ubuntu"
config.background_color = INK
HERE = Path(__file__).parent
DATA = Path(os.environ.get("TIMESSM2_DATA", HERE))
D = json.load(open(DATA / "anim2_data.json"))
BENCH = Path(os.environ.get("BENCH_DIR", HERE))
LOGO = Path(os.environ.get("LOGO_DIR", HERE)) / "timessm2_wordmark.png"   # wordmark on the page ground
SLOW = 1.25
SHOW, H = 192, 48
TIME_SCORE = {"crps": 0.5466, "mase": 0.6506, "rank": "11th of 19"}     # TIME, 98 tasks, metrics of TIME
SKATERS = [{"model": "Kumo-large-reg(q21)", "dll": 0.1336, "label": "Kumo-large"}, {"model": "TimeH2O-v1(wide)", "dll": 0.1087, "label": "TimeH2O-v1"}, {"model": "Toto2-2.5B(wide)", "dll": 0.0504, "label": "Toto-2 2.5B"}, {"model": "Timestral-5M(q21)", "dll": 0.0001, "label": "Timestral-5M"}, {"model": "Chronos-2", "dll": -0.0011}, {"model": "TimeH2O-v1-tiny(wide)", "dll": -0.0059, "label": "TimeH2O-v1-tiny"}, {"model": "TimeSSM-2", "dll": -0.0618}, {"model": "TimeSSM-2.5M(wide)", "dll": -0.6357, "label": "TimeSSM-2.5M (Oct.)"}]   # skaters, FRED weekly (3,014 series): median per-series log-likelihood gap to Laplace, nats; TimeSSM-2 35th of 95


def T(s, size=22, color=PAPER, weight=NORMAL):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


def M_(s, size=32, color=PAPER):
    return MarkupText(s, font=FONT, font_size=size, color=color)


class Frame:
    def __init__(self, x0, x1, y0, sy, span=SHOW, now=SHOW):
        self.x0, self.k, self.y0, self.sy, self.now = x0, (x1 - x0) / span, y0, sy, now

    def p(self, t, v):
        return np.array([self.x0 + self.k * t, self.y0 + self.sy * v, 0])

    def line(self, ts, vs, color=PAPER, width=2.5, opacity=1.0):
        return VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity, fill_opacity=0).set_points_as_corners(
            [self.p(t, v) for t, v in zip(ts, vs)])

    def band(self, lo, hi, color=AMBER, opacity=0.18):
        ts = np.arange(self.now, self.now + len(lo))
        pts = [self.p(t, v) for t, v in zip(ts, hi)] + [self.p(t, v) for t, v in zip(ts[::-1], lo[::-1])]
        return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=opacity)

    def fan(self, q, color=AMBER, scale=1.0):
        q = np.asarray(q)
        return VGroup(self.band(q[:, 0], q[:, 8], color, 0.22 * scale), self.band(q[:, 2], q[:, 6], color, 0.36 * scale),
                      self.line(np.arange(self.now, self.now + len(q)), q[:, 4], color, 2.5, min(1, scale)))


def board(rows, ours, key, fmt, higher, x0=-1.2, x1=4.6, y0=1.9, dy=0.42):
    """A dot plot: one line per model, name on the left, value on the right, ours in amber."""
    vals = [r[key] for r in rows]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 0.01
    X = lambda v: x0 + (x1 - x0) * ((v - lo + pad) / (hi - lo + 2 * pad) if higher else (hi + pad - v) / (hi - lo + 2 * pad))
    g = VGroup()
    for i, r in enumerate(rows):
        y = y0 - dy * i
        me = r["model"] == ours
        col = AMBER if me else MUTED
        g.add(VGroup(Line([x0, y, 0], [x1, y, 0], color=LINE, stroke_width=1),
                     T(r.get("label", r["model"]), 19, col, BOLD if me else NORMAL).next_to([x0 - 0.3, y, 0], LEFT, buff=0),
                     Dot([X(r[key]), y, 0], radius=0.09 if me else 0.065, color=col),
                     T(fmt.format(r[key]), 18, col, BOLD if me else NORMAL).next_to([x1 + 0.25, y, 0], RIGHT, buff=0)))
    return g


class Explainer2(Scene):
    def play(self, *anims, **kw):
        if "run_time" in kw:
            kw["run_time"] *= SLOW
        else:
            kw["run_time"] = SLOW * max(prepare_animation(a).run_time for a in anims)
            anims = [prepare_animation(a) for a in anims]
        super().play(*anims, **kw)

    def wait(self, duration=1.0, **kw):
        super().wait(duration * SLOW, **kw)

    def caption(self, s):
        new = T(s, 30, MUTED)
        new.scale_to_fit_width(min(new.width, 13.0)).to_edge(DOWN, buff=0.45)
        if getattr(self, "cap", None) is None:
            self.cap = new; return FadeIn(new, shift=UP * 0.1)
        old, self.cap = self.cap, new
        return AnimationGroup(FadeOut(old, run_time=0.3), FadeIn(new, shift=UP * 0.1), lag_ratio=0.7)

    def logo(self, h):
        return ImageMobject(str(LOGO)).set_height(h)

    def construct(self):
        """The version for the site: the scores first, then how the model reads time and rows, then a forecast."""
        for part in (self.intro, self.scores, self.cave, self.rows, self.forecast, self.end):
            part()

    def intro(self):
        """Logo and one line."""
        logo = self.logo
        self.cap = None
        title = logo(0.42).to_corner(UL, buff=0.4)
        self.add(title)
        intro = Group(logo(1.35), T("a 9.62M forecaster that reads covariates", 28, MUTED)).arrange(DOWN, buff=0.45)
        self.play(FadeIn(intro, shift=UP * 0.1), run_time=1.0)
        self.wait(1.4)
        self.play(FadeOut(intro), run_time=0.6)


    def cave(self):
        """Plato's cave: one phenomenon, many sampling rates."""
        logo = self.logo
        # 3b. the principle: one phenomenon, many recordings
        head = T("One phenomenon, many recordings", 30, PAPER, BOLD).move_to(UP * 2.75)
        f = lambda t: 0.75 * np.sin(2 * np.pi * (t - 6) / 24) + 0.3 * np.sin(4 * np.pi * t / 24 + 1.0)
        hx = lambda t: -4.6 + 8.8 * t / 48
        curve = FunctionGraph(lambda x: 1.55 + 0.55 * f((x + 4.6) * 48 / 8.8), x_range=[-4.6, 4.2, 0.02],
                              color=PAPER, stroke_width=3.5)
        glow = curve.copy().set_stroke(AMBER, 10, 0.12)
        self.play(FadeIn(head), self.caption("A series is a phenomenon we only see at the moments it is recorded"), run_time=1.0)
        self.play(Create(curve), FadeIn(glow), run_time=2.4)
        self.wait(1.0)
        rows = VGroup()
        for i, (lab, st) in enumerate((("every 30 min", 0.5), ("hourly", 1.0), ("every 2 h", 2.0))):
            y = 0.05 - 1.0 * i
            ts = np.arange(0, 48 + 1e-9, st)
            dots = VGroup(*[Dot([hx(t), y + 0.32 * f(t), 0], radius=0.035 if st < 1 else 0.05, color=MUTED) for t in ts])
            rows.add(VGroup(T(lab, 19, MUTED).next_to([-4.75, y, 0], LEFT, buff=0.1), dots))
        self.play(self.caption("Recorded every 30 minutes, every hour or every 2 hours, it leaves different traces"), run_time=0.9)
        for r in rows:
            src = VGroup(*[Dot([d.get_x(), 1.55 + 0.55 * f((d.get_x() + 4.6) * 48 / 8.8), 0], radius=d.radius, color=AMBER)
                           for d in r[1]])
            self.play(FadeIn(r[0]), TransformFromCopy(src, r[1]), run_time=1.3)
        self.wait(1.0)
        self.play(self.caption("Like shadows on the wall of Plato's cave, they all show the same thing"), run_time=0.9)
        self.wait(2.2)
        brace = Brace(VGroup(*[r[1] for r in rows]), RIGHT, color=AMBER, buff=0.15)
        one = T("one reading", 22, AMBER).next_to(brace, RIGHT, buff=0.15)
        self.play(GrowFromCenter(brace), FadeIn(one), self.caption(
            "So the model should read them as one: that is the inductive bias we want"), run_time=1.2)
        self.wait(2.6)
        self.play(FadeOut(VGroup(head, curve, glow, rows, brace, one)), run_time=0.8)

        # 3c. a tool from dynamical systems: a state that evolves, read every delta
        head = T("A tool from dynamical systems", 30, PAPER, BOLD).move_to(UP * 2.75)
        lam, om, R, c0 = 0.045, 2 * np.pi / 24, 1.75, np.array([-3.4, -0.35, 0])
        P = lambda t: c0 + R * np.exp(-lam * t) * np.array([np.cos(om * t), np.sin(om * t), 0])
        traj = ParametricFunction(P, t_range=[0, 36, 0.05], color=PAPER, stroke_width=2.5, stroke_opacity=0.55)
        tt = ValueTracker(0.0)
        state = always_redraw(lambda: Dot(P(tt.get_value()), radius=0.09, color=AMBER))
        lab_s = T("the state: the model's memory of the past", 19, MUTED).move_to(c0 + DOWN * 2.35)
        self.play(FadeIn(head), self.caption("Inside, the model keeps a memory of the past: a state that moves continuously in time"), run_time=1.0)
        self.add(state)
        self.play(FadeIn(lab_s), tt.animate.set_value(36), Create(traj), run_time=4.0, rate_func=linear)
        self.wait(0.8)
        eqa = T("between two readings, the state turns and fades:", 22, MUTED).move_to([2.9, 1.2, 0])
        eqb = M_("<i>x</i>  ←  <i>e</i><span size='small' rise='3500'>Δ·<i>a</i></span> · <i>x</i>  +  new input", 36, PAPER).next_to(eqa, DOWN, buff=0.35)
        self.play(self.caption("We read it every Δ hours: one step turns and fades it by a fixed amount"), FadeIn(eqa), Write(eqb),
                  run_time=1.6)
        self.wait(2.0)
        wv = ValueTracker(1.0)

        def samples():
            w = wv.get_value(); ts = np.arange(0, 36 + 1e-9, w)
            return VGroup(*[Dot(P(t), radius=0.06 if w >= 1 else 0.045, color=AMBER) for t in ts])

        smp = always_redraw(samples)
        eqc = M_("Δ = Δ<sub>0</sub> · <i>w</i>", 36, AMBER).next_to(eqb, DOWN, buff=0.6)
        wlab = always_redraw(lambda: T({0.5: "every 30 min:  w = ½", 1.0: "hourly:  w = 1", 2.0: "every 2 h:  w = 2"}
                                       [min((0.5, 1.0, 2.0), key=lambda v: abs(v - wv.get_value()))], 24, PAPER).next_to(eqc, DOWN, buff=0.35))
        self.remove(state)
        self.add(smp)
        self.play(FadeIn(smp), FadeIn(eqc), FadeIn(wlab), self.caption("The rate of the series sets the step: Δ = Δ₀ · w"), run_time=1.2)
        self.wait(2.0)
        self.play(wv.animate.set_value(2.0), run_time=0.3)
        self.wait(2.2)
        self.play(wv.animate.set_value(0.5), run_time=0.3)
        self.wait(2.2)
        self.play(wv.animate.set_value(1.0), run_time=0.3)
        self.play(self.caption("Three recordings, one trajectory, the same weights: the bias we wanted"), run_time=0.9)
        self.wait(3.0)
        self.remove(smp, wlab)
        self.play(FadeOut(VGroup(head, traj, lab_s, eqa, eqb, eqc, samples(), wlab.copy())), run_time=0.8)

        # 3d. the same knob for the attention: positions in hours
        head = T("The same knob for attention", 30, PAPER, BOLD).move_to(UP * 2.75)
        X = lambda h: -5.0 + 10.0 * h / 12
        ruler = VGroup(Line([X(0), -2.0, 0], [X(12), -2.0, 0], color=FAINT, stroke_width=1.5),
                       *[Line([X(h), -2.08, 0], [X(h), -1.92, 0], color=FAINT, stroke_width=1.5) for h in range(13)],
                       *[T(f"{h} h", 15, FAINT).move_to([X(h), -2.35, 0]) for h in range(0, 13, 2)])
        top_row = VGroup(*[Dot([X(h), 0.75, 0], radius=0.07, color=PAPER) for h in range(13)])
        bot = [Dot([X(i), -0.75, 0], radius=0.07, color=MUTED) for i in range(7)]
        bot_row = VGroup(*bot)
        lt = T("hourly", 19, MUTED).next_to(top_row, LEFT, buff=0.3)
        lb = T("every 2 h", 19, MUTED).next_to([X(0), -0.75, 0], LEFT, buff=0.3)
        self.play(FadeIn(head), self.caption("Attention compares moments by how far apart they are"), run_time=1.0)
        self.play(Create(ruler), FadeIn(top_row), FadeIn(lt), run_time=1.2)
        self.play(FadeIn(bot_row), FadeIn(lb), self.caption(
            "Counted in tokens, the 2-hourly recording lands at the wrong times"), run_time=1.2)
        mark = bot[3].copy().set_color(AMBER).scale(1.5)
        note = T("6 h, placed at 3 h", 18, AMBER).next_to(mark, DOWN, buff=0.2)
        self.play(FadeIn(mark), FadeIn(note), run_time=0.7)
        self.wait(2.2)
        eqp = M_("position = token index × <i>w</i>", 30, AMBER).move_to(UP * 1.8)
        self.play(FadeIn(eqp), self.caption("Multiply each position by w = 2: every token moves to its real time"), run_time=1.0)
        self.play(*[d.animate.move_to([X(2 * i), -0.75, 0]) for i, d in enumerate(bot)],
                  mark.animate.move_to([X(6), -0.75, 0]), note.animate.next_to([X(6), -0.75, 0], DOWN, buff=0.3), run_time=2.2)
        self.play(Transform(note, T("6 h, at 6 h", 18, AMBER).next_to([X(6), -0.75, 0], DOWN, buff=0.3)), run_time=0.6)
        self.wait(1.6)
        OM = 2 * np.pi / 12

        def dial(c, h, col):
            a = PI / 2 - OM * h
            return VGroup(Circle(0.24, color=LINE, stroke_width=1.5).move_to(c),
                          Line(c, c + 0.22 * np.array([np.cos(a), np.sin(a), 0]), color=col, stroke_width=3))

        dt = VGroup(*[dial(np.array([X(h), 1.3 - 0.05, 0]) + DOWN * 0.0, h, PAPER) for h in range(13)])
        dt.shift(DOWN * 0.0)
        db = VGroup(*[dial(np.array([X(2 * i), -0.05, 0]), 2 * i, AMBER) for i in range(7)])
        self.play(FadeOut(eqp), FadeOut(note), self.caption(
            "RoPE turns each token by an angle that grows with its position"), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(d) for d in dt], lag_ratio=0.06), run_time=1.6)
        self.play(LaggedStart(*[FadeIn(d) for d in db], lag_ratio=0.1), run_time=1.4)
        self.play(self.caption("Same hour, same angle, whatever the rate: distances are measured in time"), run_time=0.9)
        self.wait(3.4)
        self.play(FadeOut(VGroup(head, ruler, top_row, bot_row, lt, lb, mark, dt, db)), run_time=0.8)



    def rows(self):
        """Many rows, one trunk."""
        logo = self.logo
        # 5. many rows, one trunk
        head = T("Many rows, one trunk", 30, PAPER, BOLD).move_to(UP * 2.75)
        fr = [Frame(-5.6, 0.2, 1.55 - 1.15 * i, 0.22, SHOW + H) for i in range(3)]
        tgt = fr[0].line(np.arange(SHOW), D["ctx"], PAPER, 2.2)
        covs = [fr[i + 1].line(np.arange(SHOW + H), np.array(D["cov"][i]) * 0.8, TEAL, 1.8) for i in range(2)]
        now = DashedLine(fr[0].p(SHOW, 3.0), fr[2].p(SHOW, -2.6), color=FAINT, stroke_width=1.5, dash_length=0.08)
        names = VGroup(T("price", 19, PAPER), T(D["cov_names"][0], 19, TEAL), T(D["cov_names"][1], 19, TEAL))
        for n, f in zip(names, fr):
            n.next_to(f.p(SHOW + H, 0), RIGHT, buff=0.3)
        roles = VGroup(T("target", 16, FAINT), T("known ahead", 16, FAINT), T("known ahead", 16, FAINT))
        for r, n in zip(roles, names):
            r.next_to(n, DOWN, buff=0.08).align_to(n, LEFT)
        self.play(FadeIn(head), self.caption("An item: a target and the series that come with it"), run_time=1.0)
        self.play(Create(tgt), *[Create(c) for c in covs], FadeIn(now), FadeIn(names), run_time=2.2)
        self.play(FadeIn(roles), self.caption("Grid load and wind are forecast in advance: they are known past now"), run_time=1.0)
        self.wait(1.6)
        chips = VGroup(*[VGroup(RoundedRectangle(corner_radius=0.08, width=2.25, height=0.42, stroke_color=c, stroke_width=1.5,
                                                 fill_color=LINE, fill_opacity=0.6), T(s, 16, c))
                         for s, c in (("target", PAPER), ("past covariate", MUTED), ("known covariate", TEAL), ("action", AMBER))])
        for c in chips:
            c[1].move_to(c[0])
        chips.arrange(RIGHT, buff=0.2).move_to(DOWN * 2.15)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in chips], lag_ratio=0.15),
                  self.caption("Each row carries a code: its role, and what kind of quantity it is"), run_time=1.4)
        self.wait(1.8)
        self.play(FadeOut(VGroup(tgt, *covs, now, names, roles, chips)), run_time=0.7)

        # 5b. every row through the trunk, a target reads the others at the same token
        N = 10
        xs = np.linspace(-5.2, 0.6, N + 3)
        ys = (1.35, 0.35, -0.65)
        cols = (PAPER, TEAL, TEAL)
        grid = VGroup()
        for r, (y, c) in enumerate(zip(ys, cols)):
            row = VGroup()
            for j, x in enumerate(xs):
                fut = j >= N
                fill = c if not (fut and r == 0) else AMBER
                row.add(Circle(0.11, stroke_width=0, fill_color=fill, fill_opacity=0.95 if not fut or r == 0 else 0.55).move_to([x, y, 0]))
            grid.add(row)
        rl = VGroup(*[T(s, 18, c).next_to([xs[0] - 0.25, y, 0], LEFT, buff=0) for s, c, y in
                      (("price", PAPER, ys[0]), ("load", TEAL, ys[1]), ("wind", TEAL, ys[2]))])
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in grid], lag_ratio=0.2), FadeIn(rl),
                  self.caption("Every row goes through the trunk as a series of its own: patches of 16 steps, one token each"), run_time=1.6)
        layers = VGroup(*[RoundedRectangle(corner_radius=0.05, width=2.6, height=0.27, stroke_color=MUTED, stroke_width=1.2,
                                           fill_color=LINE, fill_opacity=0.6) for _ in range(8)]).arrange(UP, buff=0.07)
        layers.move_to([3.4, 0.35, 0])
        ll = VGroup(*[T(f"layer {i + 1}", 13, MUTED).move_to(l) for i, l in enumerate(layers)])
        loop = CurvedArrow(layers.get_corner(UR) + RIGHT * 0.15 + DOWN * 0.1, layers.get_corner(DR) + RIGHT * 0.15 + UP * 0.1,
                           angle=-PI * 0.9, color=AMBER, stroke_width=3)
        twice = T("x2", 18, AMBER).next_to(loop, RIGHT, buff=0.1)
        self.play(LaggedStart(*[FadeIn(VGroup(l, t), shift=UP * 0.1) for l, t in zip(layers, ll)], lag_ratio=0.08),
                  Create(loop), FadeIn(twice),
                  self.caption("The trunk: 8 layers of state space and causal attention, run twice, 224 wide"), run_time=1.6)
        self.wait(1.0)
        hl = layers[3].copy().set_stroke(AMBER, 2.5).set_fill(opacity=0)
        self.play(Create(hl), self.caption("Before each layer, every target row reads the other rows of its item"), run_time=1.0)
        j = 5
        reader = grid[0][j]
        ring = Circle(0.2, color=AMBER, stroke_width=2.5).move_to(reader)
        same = [grid[r][j] for r in (1, 2)]
        nxt = [grid[r][j + 1] for r in (1, 2)]
        arr_same = VGroup(*[Arrow(s.get_center(), reader.get_center(), buff=0.16, color=MUTED, stroke_width=2,
                                  max_tip_length_to_length_ratio=0.12) for s in same])
        self.play(Create(ring), LaggedStart(*[GrowArrow(a) for a in arr_same], lag_ratio=0.2),
                  self.caption("At the same token: an attention over the other rows"), run_time=1.2)
        self.wait(1.0)
        arr_next = VGroup(*[Arrow(s.get_center(), reader.get_center(), buff=0.16, color=TEAL, stroke_width=2.5,
                                  max_tip_length_to_length_ratio=0.12) for s in nxt])
        self.play(ReplacementTransform(arr_same, arr_next),
                  self.caption("A row known ahead is read one token later: the very patch this token forecasts"), run_time=1.4)
        self.wait(2.0)
        nullk = VGroup(RoundedRectangle(corner_radius=0.06, width=1.1, height=0.4, stroke_color=FAINT, stroke_width=1.5,
                                        fill_color=LINE, fill_opacity=0.6), T("null", 16, FAINT))
        nullk[1].move_to(nullk[0])
        nullk.next_to(reader, UP, buff=0.45)
        an = Arrow(nullk.get_bottom(), reader.get_center(), buff=0.16, color=FAINT, stroke_width=2, max_tip_length_to_length_ratio=0.15)
        self.play(FadeIn(nullk), GrowArrow(an), self.caption("A null key always sits among the sources, and it returns zero"), run_time=1.2)
        self.wait(1.2)
        self.play(FadeOut(VGroup(grid[1], grid[2], rl[1], rl[2], arr_next)),
                  self.caption("So a target alone reads only the null key: it is the univariate model, bit for bit"), run_time=1.2)
        self.wait(2.2)
        self.play(FadeIn(VGroup(grid[1], grid[2], rl[1], rl[2])), run_time=0.6)
        back = Arrow(reader.get_center(), grid[1][j].get_center(), buff=0.16, color=FAINT, stroke_width=2, max_tip_length_to_length_ratio=0.12)
        cross = Cross(back, stroke_color="#e5645e", stroke_width=3, scale_factor=0.35)
        self.play(GrowArrow(back), Create(cross), self.caption("Covariates read nothing: a covariate never depends on a target"), run_time=1.2)
        self.wait(2.0)
        self.play(FadeOut(VGroup(head, grid, rl, layers, ll, loop, twice, hl, ring, nullk, an, back, cross)), run_time=0.8)


    def forecast(self):
        """A real forecast, with and without covariates."""
        logo = self.logo
        # 6. a real forecast, with and without covariates
        P = 96
        cx, cv = D["ctx"][-P:], [c[SHOW - P:] for c in D["cov"]]
        head = T("Nord Pool day-ahead price, the next 48 hours", 26, PAPER, BOLD).move_to(UP * 2.95)
        top = Frame(-5.6, 2.6, 0.95, 0.42, P + H, P)
        low = [Frame(-5.6, 2.6, -1.35 - 0.62 * i, 0.12, P + H, P) for i in range(2)]
        ctx = top.line(np.arange(P), cx, PAPER, 2.3)
        now = DashedLine(top.p(P, 3.6), low[1].p(P, -2.5), color=FAINT, stroke_width=1.5, dash_length=0.08)
        cl = [low[i].line(np.arange(P + H), cv[i], TEAL, 1.6, 0.85) for i in range(2)]
        cn = VGroup(*[T(n, 16, TEAL).next_to(low[i].p(P + H, 0), RIGHT, buff=0.2) for i, n in enumerate(D["cov_names"])])
        self.play(FadeIn(head), Create(ctx), FadeIn(now), self.caption("A real series: four days of hourly prices"), run_time=1.6)
        alone = top.fan(D["alone"], MUTED, 0.9)
        al = T("price alone", 18, MUTED).next_to(top.p(P + H, 3.2), RIGHT, buff=0.2)
        self.play(FadeIn(alone[:2]), Create(alone[2]), FadeIn(al), self.caption("TimeSSM-2 on the price alone"), run_time=1.3)
        self.wait(1.0)
        self.play(*[Create(c) for c in cl], FadeIn(cn), self.caption("Now give it the load and wind forecasts for the next two days"), run_time=1.6)
        withc = top.fan(D["with"], AMBER)
        wl = T("with covariates", 18, AMBER).next_to(top.p(P + H, 2.4), RIGHT, buff=0.2)
        self.play(alone.animate.set_opacity(0.25), al.animate.set_opacity(0.4), FadeIn(withc[:2]), Create(withc[2]), FadeIn(wl),
                  self.caption("Same weights, same call: the target now reads its covariates"), run_time=1.5)
        truth = top.line(np.arange(P, P + H), D["truth"], PAPER, 1.6, 0.6)
        self.play(Create(truth, run_time=1.4, rate_func=linear), self.caption("What happened"))
        self.wait(1.0)
        g = D["gain_all"]
        stat = VGroup(T(f"-{g:.0%} CRPS", 36, AMBER, BOLD),
                      T(f"over {D['origins']} daily forecasts, better on {D['better']}", 18, MUTED)).arrange(DOWN, aligned_edge=RIGHT, buff=0.1)
        stat.move_to([0, -0.3, 0]).to_edge(RIGHT, buff=0.5)
        self.play(FadeIn(stat, shift=DOWN * 0.1), self.caption("Averaged over one forecast a day for the last two months"), run_time=1.0)
        self.wait(2.4)
        self.play(FadeOut(VGroup(head, ctx, now, *cl, cn, alone, al, withc, wl, truth, stat)), run_time=0.8)


    def scores(self):
        """The scores on each benchmark."""
        logo = self.logo
        # 7. the scores
        fev = json.load(open(BENCH / "fev.json"))
        gift = {r["model"]: r for r in json.load(open(BENCH / "gift.json"))}
        tim = {r["model"]: r for r in json.load(open(BENCH / "time.json"))}
        fev_rows = sorted([r for r in fev if r["sql"] is not None], key=lambda r: -r["sql"])[:11]
        for r in fev_rows:
            r["label"] = "TimeSSM-2" if r["model"] == "trunk_17_30k" else r["model"]
        head = T("fev-bench, 100 tasks", 28, PAPER, BOLD).move_to(UP * 2.75)
        sub = T("SQL skill against Seasonal Naive, %, higher is better: 7th of 55, first under 10M parameters", 18, MUTED).next_to(head, DOWN, buff=0.15)
        b = board(fev_rows, "trunk_17_30k", "sql", "{:.2f}", True, y0=1.55, dy=0.36)
        self.play(FadeIn(head), FadeIn(sub), self.caption("Scores, zero-shot, from the public results of each benchmark"), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in b], lag_ratio=0.07), run_time=1.6)
        cov = T("52.30 on the 42 tasks with covariates", 22, AMBER).to_corner(DR, buff=0.5).shift(UP * 0.8)
        self.play(FadeIn(cov), run_time=0.6)
        self.wait(2.6)
        self.play(FadeOut(VGroup(head, sub, b, cov)), run_time=0.6)

        def show(name, subline, rows, key, fmt, higher=False):
            hd = T(name, 28, PAPER, BOLD).move_to(UP * 2.75)
            sb = T(subline, 18, MUTED).next_to(hd, DOWN, buff=0.15)
            bb = board(rows, "TimeSSM-2", key, fmt, higher, y0=1.5, dy=0.4)
            self.play(FadeIn(hd), FadeIn(sb), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in bb], lag_ratio=0.07), run_time=1.6)
            self.wait(2.6)
            self.play(FadeOut(VGroup(hd, sb, bb)), run_time=0.6)

        names = ["ChakraTS-OS-10M", "PDM-Femto", "TimeH2O-v1-tiny", "TimeSSM-2 (trunk_17_30k)", "Timestral-5M",
                 "Chronos-2", "TiRex", "TimesFM-2.5"]
        rows = [dict(gift[n], model="TimeSSM-2" if "TimeSSM-2" in n else n) for n in names if n in gift]
        rows.sort(key=lambda r: r["crps"])
        show("GIFT-Eval, 97 configurations", "CRPS against Seasonal Naive, lower is better: models under 10M, and larger ones for scale",
             rows, "crps", "{:.4f}")
        names = ["Chronos-3-base", "ChakraTS-OS-10M", "Timestral-5M", "PDM-Femto", "TimeSSM-2", "Chronos-2", "TimesFM-2.5", "TiRex"]
        rows = sorted([tim[n] for n in names if n in tim], key=lambda r: r["crps"])
        show("TIME, 98 tasks", f"CRPS against Seasonal Naive, lower is better: {TIME_SCORE['rank']} on its leaderboard", rows, "crps", "{:.4f}")
        show("skaters, FRED weekly, one step ahead", "Median log-likelihood gap to a Laplace baseline, nats, higher is better: 35th of 95, up from 76th",
             SKATERS, "dll", "{:+.3f}", higher=True)


    def end(self):
        """End card."""
        logo = self.logo
        end = Group(logo(1.2),
                     T("9.62M parameters  ·  8 layers x 2 passes  ·  nine quantiles  ·  covariates and actions", 22, MUTED)).arrange(DOWN, buff=0.3)
        self.play(FadeOut(self.cap), FadeIn(end, shift=UP * 0.1), run_time=1.0)
        self.wait(2.6)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.9)



class Results2(Explainer2):
    """The short version, for LinkedIn: the scores, then one real forecast with covariates."""
    def construct(self):
        for part in (self.intro, self.scores, self.forecast, self.end):
            part()
