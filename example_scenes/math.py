import numpy as np

from phanimlib import *


class CoordinateSystemExample(Scene):
    def construct(self):
        axes = Axes(
            # x-axis ranges from -1 to 10, with a default step size of 1
            x_range=(-1, 10),
            # y-axis ranges from -2 to 2 with a step size of 0.5
            y_range=(-2, 2, 0.5),
            # The axes will be stretched so as to match the specified
            # height and width
            height=6,
            width=10,
            # Axes is made of two NumberLine mobjects.  You can specify
            # their configuration with axis_config
            axis_config=dict(
                stroke_color=GREY_A,
                stroke_width=2,
                numbers_to_exclude=[0],
            ),
            # Alternatively, you can specify configuration for just one
            # of them, like this.
            y_axis_config=dict(big_tick_numbers=[-2, 2]),
        )
        # Keyword arguments of add_coordinate_labels can be used to
        # configure the DecimalNumber mobjects which it creates and
        # adds to the axes
        axes.add_coordinate_labels(font_size=20, num_decimal_places=1)
        self.add(axes)

        # Axes descends from the CoordinateSystem class, meaning
        # you can call axes.coords_to_point, abbreviated to
        # axes.c2p, to associate a set of coordinates with a point,
        # like so:
        dot = Dot(fill_color=RED)
        dot.move_to(axes.c2p(0, 0))
        self.play(FadeIn(dot, scale=0.5))
        self.play(dot.animate.move_to(axes.c2p(3, 2)))
        self.wait()
        self.play(dot.animate.move_to(axes.c2p(5, 0.5)))
        self.wait()

        # Similarly, you can call axes.point_to_coords, or axes.p2c
        # print(axes.p2c(dot.get_center()))

        # We can draw lines from the axes to better mark the coordinates
        # of a given point.
        # Here, the always_redraw command means that on each new frame
        # the lines will be redrawn
        h_line = always_redraw(lambda: axes.get_h_line(dot.get_left()))
        v_line = always_redraw(lambda: axes.get_v_line(dot.get_bottom()))

        self.play(ShowCreation(h_line), ShowCreation(v_line))
        self.play(dot.animate.move_to(axes.c2p(3, -2)))
        self.wait()
        self.play(dot.animate.move_to(axes.c2p(1, 1)))
        self.wait()

        # If you tie the dot to a particular set of coordinates, notice
        # that as we move the axes around it respects the coordinate
        # system defined by them.
        f_always(dot.move_to, lambda: axes.c2p(1, 1))
        self.play(axes.animate.scale(0.75).to_corner(UL), run_time=2)
        self.wait()
        self.play(FadeOut(VGroup(axes, dot, h_line, v_line)))

        # Other coordinate systems you can play around with include
        # ThreeDAxes, NumberPlane, and ComplexPlane.


class GraphExample(Scene):
    def construct(self):
        axes = Axes((-3, 10), (-1, 8), height=6)
        axes.add_coordinate_labels()

        self.play(Write(axes, lag_ratio=0.01, run_time=1))

        # Axes.get_graph will return the graph of a function
        sin_graph = axes.get_graph(lambda x: 2 * math.sin(x), color=BLUE)
        # By default, it draws it so as to somewhat smoothly interpolate
        # between sampled points (x, f(x)).  If the graph is meant to have
        # a corner, though, you can set use_smoothing to False
        relu_graph = axes.get_graph(
            lambda x: max(x, 0), use_smoothing=False, color=YELLOW
        )
        # For discontinuous functions, you can specify the point of
        # discontinuity so that it does not try to draw over the gap.
        step_graph = axes.get_graph(
            lambda x: 2.0 if x > 3 else 1.0,
            discontinuities=[3],
            color=GREEN,
        )

        # Axes.get_graph_label takes in either a string or a mobject.
        # If it's a string, it treats it as a LaTeX expression.  By default
        # it places the label next to the graph near the right side, and
        # has it match the color of the graph
        sin_label = axes.get_graph_label(sin_graph, "\\sin(x)")
        relu_label = axes.get_graph_label(relu_graph, Text("ReLU"))
        step_label = axes.get_graph_label(step_graph, Text("Step"), x=4)

        self.play(ShowCreation(sin_graph), FadeIn(sin_label, RIGHT))
        self.wait(2)
        self.play(
            ReplacementTransform(sin_graph, relu_graph),
            FadeTransform(sin_label, relu_label),
        )
        self.wait()
        self.play(
            ReplacementTransform(relu_graph, step_graph),
            FadeTransform(relu_label, step_label),
        )
        self.wait()

        parabola = axes.get_graph(lambda x: 0.25 * x**2)
        parabola.set_stroke(BLUE)
        self.play(FadeOut(step_graph), FadeOut(step_label), ShowCreation(parabola))
        self.wait()

        # You can use axes.input_to_graph_point, abbreviated
        # to axes.i2gp, to find a particular point on a graph
        dot = Dot(fill_color=RED)
        dot.move_to(axes.i2gp(2, parabola))
        self.play(FadeIn(dot, scale=0.5))

        # A value tracker lets us animate a parameter, usually
        # with the intent of having other mobjects update based
        # on the parameter
        x_tracker = ValueTracker(2)
        dot.add_updater(lambda d: d.move_to(axes.i2gp(x_tracker.get_value(), parabola)))

        self.play(x_tracker.animate.set_value(4), run_time=3)
        self.play(x_tracker.animate.set_value(-2), run_time=3)
        self.wait()


class ImplicitSurfaceExample(ThreeDScene):
    """Show a torus knot and a gyroid level set as implicit surfaces."""

    def construct(self):
        def trefoil_field(x, y, z, tube_radius=0.55, samples=120):
            t = np.linspace(0, TAU, samples, endpoint=False)
            curve = np.stack(
                [
                    (2 + np.cos(3 * t)) * np.cos(2 * t),
                    (2 + np.cos(3 * t)) * np.sin(2 * t),
                    np.sin(3 * t),
                ],
                axis=-1,
            )
            nearest = np.full(np.broadcast(x, y, z).shape, np.inf)
            for px, py, pz in curve:
                nearest = np.minimum(
                    nearest, (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2
                )
            return nearest - tube_radius**2

        def gyroid_field(x, y, z):
            return (
                np.sin(x) * np.cos(y)
                + np.sin(y) * np.cos(z)
                + np.sin(z) * np.cos(x)
            )

        self.add(SpaceSkybox(star_density=1.4, nebula_strength=1.2, twinkle=0.25))
        self.add_bloom(threshold=0.53, intensity=0.7, radius=4)

        title = Text("Implicit surfaces", font_size=42).to_edge(UP)
        title.fix_in_frame()
        self.add(title)

        knot = ImplicitSurface(
            trefoil_field,
            x_range=(-3.6, 3.6),
            y_range=(-3.6, 3.6),
            z_range=(-3.6, 3.6),
            resolution=44,
            color=Color("#ffb347"),
            shading=(0.4, 0.3, 0.4),
        )
        knot_label = Text(
            "Torus knot: distance to a trefoil curve = 0", font_size=26
        ).to_edge(DOWN)
        knot_label.fix_in_frame()
        self.add(knot_label)
        self.play(FadeIn(knot), run_time=1.5)
        self.play(Rotate(knot, TAU, axis=UP), run_time=5)
        self.wait(0.5)

        gyroid = ImplicitSurface(
            gyroid_field,
            x_range=(-PI, PI),
            y_range=(-PI, PI),
            z_range=(-PI, PI),
            resolution=32,
            level=-0.9,
            color=Color("#4dd0e1"),
            shading=(0.35, 0.25, 0.35),
        )
        level = ValueTracker(-0.9)
        gyroid.add_updater(lambda mob: mob.set_level(level.get_value()))
        gyroid_label = Text(
            "Gyroid level set: level moves from -0.9 to 0.9", font_size=24
        ).to_edge(DOWN)
        gyroid_label.fix_in_frame()

        self.play(FadeOut(knot), FadeOut(knot_label), run_time=1)
        self.play(FadeIn(gyroid), FadeIn(gyroid_label), run_time=1)
        self.play(level.animate.set_value(0.9), run_time=5, rate_func=smooth)
        self.play(level.animate.set_value(-0.9), run_time=4, rate_func=smooth)
        self.wait(1)
