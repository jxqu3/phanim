from phanimlib import *


class UpdatersExample(Scene):
    def construct(self):
        square = Square()
        square.set_fill(BLUE_E, 1)

        # On all frames, the constructor Brace(square, UP) will
        # be called, and the mobject brace will set its data to match
        # that of the newly constructed object
        brace = always_redraw(Brace, square, UP)

        label = Typst("Width =")
        number = DecimalNumber(0.00)
        width_label = VGroup(label, number).arrange(RIGHT)

        # This ensures that the method width_label.next_to(brace, UP)
        # is called on every frame
        width_label.always.next_to(brace, UP)
        # You could also write the following equivalent line
        # width_label.add_updater(lambda m: m.next_to(brace, UP))

        # If the argument itself might change, you can use f_always,
        # for which the arguments following the initial Mobject method
        # should be functions returning arguments to that method.
        # The following line ensures that number.set_value(square.get_width)
        # is called every frame
        number.f_always.set_value(square.get_width)
        # You could also write the following equivalent line
        # number.add_updater(lambda m: m.set_value(square.get_width()))

        self.add(square, brace, width_label)

        # Notice that the brace and label track with the square
        self.play(
            square.animate.scale(2),
            rate_func=there_and_back,
            run_time=2,
        )
        self.wait()
        self.play(square.animate.set_width(5, stretch=True), run_time=3)
        self.wait()
        self.play(square.animate.set_width(2), run_time=3)
        self.wait()

        # In general, you can always call Mobject.add_updater, and pass in
        # a function that you want to be called on every frame.  The function
        # should take in either one argument, the mobject, or two arguments,
        # the mobject and the amount of time since the last frame.
        now = self.time
        w0 = square.get_width()
        square.add_updater(lambda m: m.set_width(w0 * math.sin(self.time - now) + w0))
        self.wait(4 * PI)

        # Time based
        square.clear_updaters()
        square.add_updater(lambda m, dt: m.rotate(dt))
        self.wait(6)
