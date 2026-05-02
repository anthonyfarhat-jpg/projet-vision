from sympy import symbols, Eq, solve

def solve_expression(expr):
    if '=' in expr:
        x = symbols('x')

        left, right = expr.split('=')

        return solve(Eq(eval(left), eval(right)), x)
    else:
        return eval(expr)