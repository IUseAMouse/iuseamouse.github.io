"""TimeSSM-10M in thirty seconds, for the site: the series, RateIN choosing rates, the trunk, the fans mixed back.
The forecasts are those of TimeSSM-10M on one hourly series of UCI electricity (anim_data.py)."""
import json
from pathlib import Path

import numpy as np
from manim import *

INK, PAPER, AMBER, MUTED, FAINT, LINE = "#0f1422", "#f3f1ea", "#ffb23e", "#a3a9b9", "#7f8594", "#2a3248"
FONT = "Ubuntu"
config.background_color = INK
D = json.load(open(Path(__file__).with_name("anim_data.json")))
CTX, TRUTH = np.array(D["ctx"]), np.array(D["truth"])
SHOW, H = 192, 72
LABEL = {"x1/4": "every 4 h", "x1/2": "every 2 h", "x1": "hourly", "x2": "every 30 min"}
STEP = {"x1/4": 4, "x1/2": 2, "x1": 1, "x2": 0.5}


def T(s, size=22, color=PAPER, weight=NORMAL):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


class Frame:
    """Maps step t (0 = first shown step of the context, SHOW = now) and value v to the screen."""

    def __init__(self, x0, x1, y0, sy):
        self.x0, self.k, self.y0, self.sy = x0, (x1 - x0) / SHOW, y0, sy

    def p(self, t, v):
        return np.array([self.x0 + self.k * t, self.y0 + self.sy * v, 0])

    def line(self, ts, vs, color=PAPER, width=2.5, opacity=1.0):
        return VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity, fill_opacity=0).set_points_as_corners(
            [self.p(t, v) for t, v in zip(ts, vs)])

    def band(self, lo, hi, color=AMBER, opacity=0.18):
        ts = np.arange(SHOW, SHOW + len(lo))
        pts = [self.p(t, v) for t, v in zip(ts, hi)] + [self.p(t, v) for t, v in zip(ts[::-1], lo[::-1])]
        return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=opacity)

    def fan(self, q, color=AMBER, scale=1.0):
        q = np.asarray(q)
        return VGroup(self.band(q[:, 0], q[:, 8], color, 0.22 * scale), self.band(q[:, 2], q[:, 6], color, 0.36 * scale),
                      self.line(np.arange(SHOW, SHOW + len(q)), q[:, 4], color, 2.5, min(1, scale)))


def context(frame, width=2.5, color=PAPER):
    c = CTX[-SHOW:]
    return frame.line(np.arange(SHOW), c, color, width)


def resampled(frame, f):
    """The shown context read at rate f, as dots on its own grid (block means, or the line read twice as often)."""
    c = CTX[-SHOW:]
    if f >= 1:
        f = int(f); m = c.reshape(-1, f).mean(1); ts = np.arange(len(m)) * f + (f - 1) / 2
    else:
        ts = np.arange(0, SHOW - 1 + 1e-9, f); m = np.interp(ts, np.arange(SHOW), c)
    return frame.line(ts, m, PAPER, 1.6, 0.9), ts, m


class Explainer(Scene):
    def caption(self, s):
        new = T(s, 30, MUTED).to_edge(DOWN, buff=0.45)
        if getattr(self, "cap", None) is None:
            self.cap = new; return FadeIn(new, shift=UP * 0.1)
        old, self.cap = self.cap, new
        return AnimationGroup(FadeOut(old, run_time=0.3), FadeIn(new, shift=UP * 0.1), lag_ratio=0.7)

    def construct(self):
        self.cap = None
        title = T("TimeSSM-10M", 26, PAPER, BOLD).to_corner(UL, buff=0.45)
        self.add(title)

        # 1. the series
        top = Frame(-5.6, 1.0, 1.0, 0.55)
        now = DashedLine(top.p(SHOW, -2.6), top.p(SHOW, 3.6), color=FAINT, stroke_width=1.5, dash_length=0.08)
        ctx = context(top)
        self.play(Create(ctx, run_time=2.4, rate_func=linear), self.caption("An hourly series: the past the model reads"))
        now_lbl = T("now", 18, FAINT).next_to(now, UP, buff=0.08)
        self.play(FadeIn(now), FadeIn(now_lbl), run_time=0.5)
        self.wait(0.4)

        # 2. RateIN: several rates, each scored on its own past
        rows, bars, keys = VGroup(), VGroup(), list(LABEL)
        maes = np.array([D["rates"][k]["mae"] for k in keys])
        self.play(VGroup(ctx, now, now_lbl).animate.set_stroke(opacity=0).set_fill(opacity=0), self.caption(
            "RateIN reads the past at several rates and scores each one on its own past"), run_time=0.8)
        for i, k in enumerate(keys):
            fr = Frame(-4.4, 0.4, 2.1 - 1.25 * i, 0.17)
            ln, _, _ = resampled(fr, STEP[k])
            held = Rectangle(width=fr.k * H, height=1.05, stroke_width=0, fill_color=LINE, fill_opacity=0.55)
            held.move_to(fr.p(SHOW - H / 2, 0.6))
            lab = T(LABEL[k], 20, MUTED).next_to(fr.p(0, 0.6), LEFT, buff=0.25)
            bar = Rectangle(width=4.2 * maes[i] / maes.max(), height=0.3, stroke_width=0, fill_color=MUTED,
                            fill_opacity=0.8).move_to(np.array([1.3, fr.y0 + 0.1, 0]), aligned_edge=LEFT)
            rows.add(VGroup(held, ln, lab)); bars.add(bar)
        lab = T("backtest error", 18, FAINT).next_to(bars[0], UP, buff=0.25).align_to(bars[0], LEFT)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.18), run_time=1.6)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.15), FadeIn(lab), run_time=1.4)
        keep = [keys.index(k) for k in D["keep"]]
        self.play(*[bars[i].animate.set_fill(AMBER, 1) for i in keep],
                  *[rows[i][2].animate.set_color(AMBER) for i in keep],
                  *[m.animate.set_opacity(0.25) for i in range(4) if i not in keep for m in (rows[i][0], rows[i][2], bars[i])],
                  *[rows[i][1].animate.set_stroke(opacity=0.25) for i in range(4) if i not in keep], run_time=0.9)
        self.wait(0.8)
        self.play(FadeOut(VGroup(rows, bars, lab)), run_time=0.6)

        # 3. the trunk
        self.play(self.caption("The trunk, 9.98M weights: four layers of S4D and causal attention, run twice"), run_time=0.6)
        seg = Frame(-6.2, -3.2, 0.6, 0.32)
        piece = context(seg, 2)
        self.play(FadeIn(piece), run_time=0.5)
        cuts = VGroup(*[Line(seg.p(t, -2.2), seg.p(t, 3.2), color=FAINT, stroke_width=1) for t in range(16, SHOW, 16)])
        plab = T("patches of 16 steps", 18, FAINT).next_to(seg.p(SHOW / 2, -2.4), DOWN)
        self.play(Create(cuts), FadeIn(plab), run_time=0.8)
        toks = VGroup(*[Circle(0.09, color=PAPER, fill_opacity=0.9, stroke_width=0) for _ in range(12)]).arrange(
            RIGHT, buff=0.1).move_to(np.array([-0.9, -1.7, 0]))
        fut = VGroup(*[Circle(0.09, color=AMBER, fill_opacity=1, stroke_width=0) for _ in range(4)]).arrange(
            RIGHT, buff=0.1).next_to(toks, RIGHT, buff=0.22)
        self.play(TransformFromCopy(piece, toks), run_time=0.9)
        flab = T("future tokens", 16, AMBER).next_to(fut, DOWN, buff=0.15)
        self.play(FadeIn(fut, shift=LEFT * 0.2), FadeIn(flab), run_time=0.6)
        layers = VGroup()
        for i in range(4):
            a = RoundedRectangle(corner_radius=0.06, width=1.55, height=0.42, stroke_color=MUTED, stroke_width=1.5,
                                 fill_color=LINE, fill_opacity=0.6)
            b = a.copy()
            row = VGroup(VGroup(a, T("S4D", 17)), VGroup(b, T("attention", 17))).arrange(RIGHT, buff=0.12)
            for box in row:
                box[1].move_to(box[0])
            layers.add(row)
        layers.arrange(UP, buff=0.12).move_to(np.array([0.35, 0.75, 0]))
        loop = CurvedArrow(layers.get_corner(UR) + RIGHT * 0.2 + DOWN * 0.1, layers.get_corner(DR) + RIGHT * 0.2 + UP * 0.1,
                           angle=-PI * 0.9, color=AMBER, stroke_width=3)
        twice = T("x2, same weights", 18, AMBER).next_to(loop, RIGHT, buff=0.12)
        up = Arrow(VGroup(toks, fut).get_top(), layers.get_bottom(), buff=0.12, color=FAINT, stroke_width=2,
                   max_tip_length_to_length_ratio=0.12)
        self.play(GrowArrow(up), LaggedStart(*[FadeIn(r, shift=UP * 0.15) for r in layers], lag_ratio=0.2), run_time=1.3)
        self.play(Create(loop), FadeIn(twice), run_time=0.8)
        glow = layers.copy().set_stroke(AMBER, 2.5).set_fill(opacity=0)
        for _ in range(2):
            self.play(LaggedStart(*[ShowPassingFlash(r, time_width=0.6) for r in glow], lag_ratio=0.25), run_time=0.9)
        head = VGroup(*[Line(ORIGIN, RIGHT * 0.55, color=AMBER, stroke_width=2, stroke_opacity=0.35 + 0.65 * (1 - abs(i - 4) / 4))
                        for i in range(9)]).arrange(DOWN, buff=0.07).next_to(layers, RIGHT, buff=3.9).shift(DOWN * 0.1)
        to_head = Arrow(twice.get_right() + RIGHT * 0.1 + DOWN * 0.0, head.get_left(), buff=0.1, color=FAINT, stroke_width=2,
                        max_tip_length_to_length_ratio=0.2)
        hlab = T("nine quantiles", 18, AMBER).next_to(head, DOWN, buff=0.2)
        self.play(GrowArrow(to_head), LaggedStart(*[Create(l) for l in head], lag_ratio=0.08), FadeIn(hlab), run_time=1.1)
        self.wait(0.6)
        self.play(FadeOut(VGroup(piece, cuts, plab, toks, fut, flab, layers, loop, twice, up, glow, head, to_head, hlab)),
                  run_time=0.6)

        # 4. back on the hourly grid, mixed
        fans = [top.fan(D["rates"][k]["q"], AMBER, 0.75) for k in D["keep"]]
        tags = VGroup(*[T(LABEL[k], 18, AMBER) for k in D["keep"]])
        self.play(ctx.animate.set_stroke(opacity=1), now.animate.set_stroke(opacity=1), now_lbl.animate.set_fill(opacity=1), self.caption(
            "Each kept rate forecasts every horizon in one pass, back on the hourly grid"), run_time=0.8)
        for f, t, dy in zip(fans, tags, (0.35, -0.05)):
            t.next_to(top.p(SHOW + H, 0), RIGHT, buff=0.2).shift(UP * dy * 2)
            self.play(FadeIn(f[:2]), Create(f[2]), FadeIn(t), run_time=1.0)
        mix = top.fan(D["mix"])
        mix2 = mix.copy()
        self.play(ReplacementTransform(fans[0], mix), ReplacementTransform(fans[1], mix2), FadeOut(tags),
                  self.caption("RateIN mixes them: the forecast of TimeSSM-10M"), run_time=1.2)
        self.remove(mix2)
        truth = top.line(np.arange(SHOW, SHOW + H), TRUTH, PAPER, 1.6, 0.55)
        what = T("what happened", 16, FAINT).next_to(top.p(SHOW + H, TRUTH[-1]), RIGHT, buff=0.15)
        self.play(Create(truth, run_time=1.6, rate_func=linear), FadeIn(what))
        self.wait(0.8)
        score = VGroup(T("0.4763", 40, AMBER, BOLD), T("GIFT-Eval CRPS, 97 configurations, zero-shot", 20, MUTED)).arrange(
            DOWN, aligned_edge=RIGHT, buff=0.12).to_corner(DR, buff=0.5).shift(UP * 0.75)
        self.play(FadeIn(score, shift=DOWN * 0.1), run_time=0.8)
        self.wait(2.2)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title], run_time=0.9)
        self.wait(0.3)
