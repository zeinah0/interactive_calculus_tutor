#!/usr/bin/env python3


import sys
import math
from typing import Optional, Tuple, List
import textwrap

import sympy as sp

# try optional imports
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

try:
    import streamlit as st
    HAS_STREAMLIT = True
except Exception:
    HAS_STREAMLIT = False

# -------------------------
# Utility helpers
# -------------------------
def parse_expression(expr_str: str, var_str: str = 'x') -> Tuple[sp.Expr, sp.Symbol]:
    """Parse string to sympy expression and symbol."""
    var = sp.Symbol(var_str)
    try:
        expr = sp.sympify(expr_str, evaluate=False)
    except Exception as e:
        raise ValueError(f"Could not parse expression: {e}")
    return expr, var

def is_rational_function(expr: sp.Expr, var: sp.Symbol) -> bool:
    """Return True if expr is a rational function in var (polynomial ratio)."""
    try:
        num, den = sp.fraction(sp.together(sp.simplify(expr)))
        return num.is_polynomial(var) and den.is_polynomial(var)
    except Exception:
        return False

def find_linear_inner(expr: sp.Expr, var: sp.Symbol) -> Optional[sp.Expr]:
    """
    Look for subexpressions of form a*var + b inside functions (sin, cos, exp, log, etc).
    Return the linear subexpression if found.
    """
    for sub in sp.preorder_traversal(expr):
        if sub.is_Add or sub.is_Mul:
            # check if linear in var
            try:
                poly = sp.Poly(sub, var)
                if poly.total_degree() == 1:
                    # ensure it's not just var itself (we prefer non-trivial linear)
                    if sub != var:
                        return sub
            except Exception:
                continue
    return None

def contains_sqrt_of_quadratic(expr: sp.Expr, var: sp.Symbol) -> bool:
    """Detect common trig-substitution pattern sqrt(a - b*x**2)"""
    for sub in sp.preorder_traversal(expr):
        if sub.func == sp.sqrt:
            inner = sub.args[0]
            # check inner is quadratic in var
            try:
                poly = sp.Poly(sp.expand(inner), var)
                if poly.degree() == 2:
                    return True
            except Exception:
                continue
    return False

def pick_u_for_parts(expr: sp.Expr, var: sp.Symbol) -> Optional[sp.Expr]:
    """
    Heuristic to pick u for integration by parts.
    Preference: log(x), inverse trig, polynomial (highest degree), x, trig, exp last.
    """
    # common candidates
    candidates = []
    # logs
    if any(sub.func == sp.log for sub in sp.preorder_traversal(expr)):
        for sub in sp.preorder_traversal(expr):
            if sub.func == sp.log:
                return sub
    # polynomials: choose highest power of var
    poly = sp.Poly(sp.simplify(sp.expand(expr)), var) if expr.is_polynomial(var) else None
    if poly:
        deg = poly.degree()
        if deg >= 1:
            return var**deg
    # check for arctan or other inverse trig
    for sub in sp.preorder_traversal(expr):
        if sub.func == sp.atan:
            return sub
    # fallback: try var if present
    if expr.has(var):
        return var
    return None

def safe_simplify(expr):
    try:
        return sp.simplify(expr)
    except Exception:
        return expr

# -------------------------
# Strategy implementations
# -------------------------
def strategy_substitution(expr: sp.Expr, var: sp.Symbol) -> Optional[dict]:
    """
    Attempt substitution strategy.
    Returns dict with keys:
      'u_expr' : expression chosen for substitution (u = u_expr)
      'du_dx'  : derivative du/dx
      'transformed' : expr in terms of u (after substitution)
      'solution_u'  : integral in terms of u if solvable
      'final' : back-substituted antiderivative (if solvable)
    """
    # try linear inner substitution: u = a*x + b
    linear = find_linear_inner(expr, var)
    if linear is not None:
        u = sp.symbols('u')
        du_dx = sp.diff(linear, var)
        subs_expr = sp.simplify(expr.subs(linear, u) * (1/du_dx))
        # try integrating wrt u
        try:
            sol_u = sp.integrate(subs_expr, u)
            final = sp.simplify(sol_u.subs(u, linear))
            return {'u_expr': linear, 'du_dx': du_dx, 'transformed': subs_expr, 'solution_u': sol_u, 'final': final}
        except Exception:
            # fallback: try integrate(expr, var) directly to know if sympy can
            return None

    # try trig substitution pattern sqrt(a - b*x**2)
    if contains_sqrt_of_quadratic(expr, var):
        t = sp.symbols('t')
        # propose x = sin(t) substitution
        subs = expr.subs(var, sp.sin(t)) * sp.cos(t)  # dx = cos(t) dt
        try:
            sol_t = sp.integrate(subs, t)
            final = sp.simplify(sol_t.subs(t, sp.asin(var)))
            return {'u_expr': sp.sin(sp.symbols('t')), 'du_dx': sp.cos(sp.symbols('t')), 'transformed': subs, 'solution_u': sol_t, 'final': final}
        except Exception:
            return None

    return None

def strategy_partial_fractions(expr: sp.Expr, var: sp.Symbol) -> Optional[dict]:
    """
    Attempt partial fractions for rational functions.
    Returns dict if succeeded.
    """
    if not is_rational_function(expr, var):
        return None
    try:
        apart_expr = sp.apart(sp.together(sp.simplify(expr)), var)
        sol = sp.integrate(apart_expr, var)
        return {'apart': apart_expr, 'solution': sol}
    except Exception:
        return None

def strategy_integration_by_parts(expr: sp.Expr, var: sp.Symbol) -> Optional[dict]:
    """
    Attempt integration by parts using heuristic u choice.
    Returns dict with u, du, dv, v, integral_by_parts_result if possible.
    """
    u = pick_u_for_parts(expr, var)
    if u is None:
        return None
    try:
        du = sp.diff(u, var)
        dv = sp.simplify(expr / u)
        # integrate dv to get v
        v = sp.integrate(dv, var)
        if isinstance(v, sp.Integral):
            return None
        # compute integral u*v - ∫v du
        inner = sp.simplify(v * du)
        inner_int = sp.integrate(inner, var)
        if isinstance(inner_int, sp.Integral):
            return None
        result = sp.simplify(u * v - inner_int)
        return {'u': u, 'du': du, 'dv': dv, 'v': v, 'result': result}
    except Exception:
        return None

# -------------------------
# Tutor Core
# -------------------------
class IntegrationTutor:
    def __init__(self, expr: sp.Expr, var: sp.Symbol):
        self.expr = expr
        self.var = var
        self.strategies_tried = []

    def detect_strategies(self) -> List[str]:
        """Return list of suggested strategies in order."""
        suggestions = []
        # substitution if linear inner or sqrt quadratic
        if find_linear_inner(self.expr, self.var) is not None or contains_sqrt_of_quadratic(self.expr, self.var):
            suggestions.append('substitution')
        # partial fractions if rational
        if is_rational_function(self.expr, self.var):
            suggestions.append('partial_fractions')
        # integration by parts applicable maybe
        if pick_u_for_parts(self.expr, self.var) is not None:
            suggestions.append('integration_by_parts')
        # always add direct sympy attempt
        suggestions.append('direct_sympy')
        return suggestions

    def attempt_direct(self):
        try:
            res = sp.integrate(self.expr, self.var)
            if isinstance(res, sp.Integral):
                return None
            return safe_simplify(res)
        except Exception:
            return None

    def guide_substitution(self) -> Optional[str]:
        info = strategy_substitution(self.expr, self.var)
        if info is None:
            return None
        # Build human friendly step-by-step text
        u_expr = info['u_expr']
        du_dx = info['du_dx']
        transformed = safe_simplify(info['transformed'])
        sol_u = safe_simplify(info['solution_u'])
        final = safe_simplify(info['final'])
        steps = []
        steps.append(f"Detected substitution: let u = {sp.pretty(u_expr)}")
        steps.append(f"Then du/d{self.var} = {sp.pretty(du_dx)} → dx = du / ({sp.pretty(du_dx)})")
        steps.append(f"Transform integrand into u: integral becomes ∫ {sp.pretty(transformed)} du")
        steps.append(f"Integrate in u: ∫ ... du = {sp.pretty(sol_u)}")
        steps.append(f"Back-substitute u = {sp.pretty(u_expr)}: result = {sp.pretty(final)} + C")
        return "\n".join(steps)

    def guide_partial_fractions(self) -> Optional[str]:
        info = strategy_partial_fractions(self.expr, self.var)
        if info is None:
            return None
        apart = info['apart']
        sol = safe_simplify(info['solution'])
        steps = []
        steps.append("Detected rational function → apply partial fraction decomposition.")
        steps.append(f"Partial fraction form: {sp.pretty(apart)}")
        steps.append(f"Integrate term-by-term to get: {sp.pretty(sol)} + C")
        return "\n".join(steps)

    def guide_integration_by_parts(self) -> Optional[str]:
        info = strategy_integration_by_parts(self.expr, self.var)
        if info is None:
            return None
        u = info['u']; du = info['du']; dv = info['dv']; v = info['v']; res = info['result']
        steps = []
        steps.append(f"Integration by parts heuristic: choose u = {sp.pretty(u)}, dv = {sp.pretty(dv)} d{self.var}")
        steps.append(f"Compute du = {sp.pretty(du)} d{self.var} and v = ∫ dv = {sp.pretty(v)}")
        steps.append(f"Apply ∫ u dv = u*v - ∫ v du")
        steps.append(f"Compute ∫ v du and finalize: result = {sp.pretty(res)} + C")
        return "\n".join(steps)

    def get_step_by_step(self) -> Tuple[str, str]:
        """
        Return (best_method_name, textual_steps). Try strategies in recommended order.
        method names: substitution, partial_fractions, integration_by_parts, direct_sympy, none
        """
        suggestions = self.detect_strategies()
        # try each suggestion
        for s in suggestions:
            if s == 'substitution':
                txt = self.guide_substitution()
                if txt:
                    return 'substitution', txt
            elif s == 'partial_fractions':
                txt = self.guide_partial_fractions()
                if txt:
                    return 'partial_fractions', txt
            elif s == 'integration_by_parts':
                txt = self.guide_integration_by_parts()
                if txt:
                    return 'integration_by_parts', txt
            elif s == 'direct_sympy':
                res = self.attempt_direct()
                if res is not None:
                    txt = "Direct symbolic integration using SymPy succeeded.\n"
                    txt += f"Result: {sp.pretty(res)} + C"
                    return 'direct_sympy', txt
        # if none
        return 'none', "Could not find a step-by-step derivation using built heuristics. You may try transformations (expand, factor) or numeric definite integration."

    def integrate_indefinite(self) -> Tuple[Optional[sp.Expr], str]:
        """Return (antiderivative_expr or None, method_name)"""
        # try direct
        res = self.attempt_direct()
        if res is not None:
            return res, 'direct_sympy'
        # try partial fractions
        pf = strategy_partial_fractions(self.expr, self.var)
        if pf is not None:
            return safe_simplify(pf['solution']), 'partial_fractions'
        # substitution
        sub = strategy_substitution(self.expr, self.var)
        if sub is not None:
            return safe_simplify(sub['final']), 'substitution'
        # integration by parts
        ibp = strategy_integration_by_parts(self.expr, self.var)
        if ibp is not None:
            return safe_simplify(ibp['result']), 'integration_by_parts'
        return None, 'none'

    def integrate_definite(self, a: float, b: float) -> Tuple[Optional[sp.Expr], Optional[float], str]:
        """
        Try symbolic definite integral, else indefinite-then-eval, else numeric.
        Return (antiderivative_expr or None, numeric_value or None, method_description)
        """
        try:
            integral = sp.integrate(self.expr, (self.var, a, b))
            if not isinstance(integral, sp.Integral):
                return None, float(sp.N(integral)), 'direct_symbolic_definite'
        except Exception:
            pass
        ind, method = self.integrate_indefinite()
        if ind is not None:
            try:
                val = float(sp.N(ind.subs(self.var, b) - ind.subs(self.var, a)))
                return ind, val, f'indefinite_then_evaluate ({method})'
            except Exception:
                pass
        # numeric fallback
        try:
            f = sp.lambdify(self.var, self.expr, 'mpmath')
            import mpmath as mp
            mp.mp.dps = 50
            val = mp.quad(lambda x: f(x), [a, b])
            return None, float(val), 'numeric_mpmath_quad'
        except Exception as e:
            return None, None, f'numeric_failed: {e}'

# -------------------------
# CLI Interaction
# -------------------------
def cli_run():
    print("="*60)
    print("Interactive Step-by-Step Calculus Tutor (Integration)")
    print("You will be asked to enter an integrand and its variable (default x).")
    print("The tutor will propose strategies and show step-by-step solution when possible.")
    print("="*60)
    expr_str = input("Enter integrand (example: x*exp(x) or sin(x)**2): ").strip()
    var_str = input("Enter integration variable (default: x): ").strip() or 'x'
    try:
        expr, var = parse_expression(expr_str, var_str)
    except ValueError as e:
        print(f"Error parsing expression: {e}")
        return

    tutor = IntegrationTutor(expr, var)

    # Show suggested strategies
    suggested = tutor.detect_strategies()
    print("\nSuggested strategies (in order):", ", ".join(suggested))
    method, steps_text = tutor.get_step_by_step()
    print("\n--- Step-by-step guidance ---\n")
    print(steps_text)
    print("\n--- Attempt full symbolic integration ---")
    antideriv, method_name = tutor.integrate_indefinite()
    if antideriv is not None:
        print(f"Antiderivative found (method: {method_name}):")
        print(sp.pretty(antideriv))
        print("\nVerify by differentiating the result:")
        diff_check = sp.simplify(sp.diff(antideriv, var) - expr)
        if diff_check == 0:
            print("Verification OK: derivative(antiderivative) equals integrand.")
        else:
            print("Warning: derivative of antiderivative differs from integrand (check branches/simplification).")
    else:
        print("No antiderivative found by heuristics/sympy.")

    # Offer definite integral numeric evaluation
    choice = input("\nDo you want to compute a definite integral numeric value? (y/n): ").strip().lower()
    if choice == 'y':
        try:
            a = float(input("Enter lower bound a: "))
            b = float(input("Enter upper bound b: "))
        except Exception:
            print("Invalid bounds. Aborting numeric definite evaluation.")
            return
        ind, val, method_desc = tutor.integrate_definite(a, b)
        if val is not None:
            print(f"\nDefinite integral approximate value = {val}    (method: {method_desc})")
            # optional plot integrand on [a,b]
            if HAS_MATPLOTLIB:
                plot_choice = input("Plot integrand on [a,b]? (y/n): ").strip().lower()
                if plot_choice == 'y':
                    xs = [a + i*(b-a)/500.0 for i in range(501)]
                    fnum = sp.lambdify(var, expr, 'numpy')
                    import numpy as np
                    ys = fnum(np.array(xs, dtype=float))
                    plt.figure(figsize=(6,3))
                    plt.plot(xs, ys)
                    plt.title(f"Integrand plot on [{a}, {b}]")
                    plt.grid(True)
                    plt.show()
        else:
            print(f"Could not compute definite integral. reason: {method_desc}")

    print("\nSession finished. You can use this tutor to create step-by-step explanations for many integrals.")
    print("For including in your CV: save example sessions, tests, and a short demo GIF or video.")

# -------------------------
# Optional Streamlit UI
# -------------------------
def streamlit_app():
    st.title("Interactive Step-by-Step Calculus Tutor — Integration")
    st.write("Enter an integrand and the integration variable. The tutor will suggest a strategy and show steps.")
    expr_str = st.text_input("Integrand (SymPy syntax)", value="x*sp.exp(x)".replace("sp.", ""))
    var_str = st.text_input("Variable", value="x")
    if st.button("Analyze & Solve"):
        # parse expression
        try:
            expr, var = parse_expression(expr_str, var_str)
        except Exception as e:
            st.error(f"Error parsing expression: {e}")
            return
        tutor = IntegrationTutor(expr, var)
        suggested = tutor.detect_strategies()
        st.subheader("Suggested strategies")
        st.write(", ".join(suggested))
        method, steps_text = tutor.get_step_by_step()
        st.subheader("Step-by-step guidance")
        st.text(steps_text)
        # full antiderivative attempt
        antideriv, mname = tutor.integrate_indefinite()
        st.subheader("Antiderivative attempt")
        if antideriv is not None:
            st.latex(sp.latex(antideriv))
            st.write(f"method: {mname}")
            # show verification
            diff_check = sp.simplify(sp.diff(antideriv, var) - expr)
            if diff_check == 0:
                st.success("Verification OK: derivative(antiderivative) equals integrand.")
            else:
                st.warning("Derivative of antiderivative may differ from integrand (branch/simplification issues).")
        else:
            st.info("No antiderivative found by heuristics or SymPy.")
        # definite integrals
        st.subheader("Definite integral (optional numeric)")
        a = st.text_input("lower bound a", value="0")
        b = st.text_input("upper bound b", value="1")
        if st.button("Compute definite integral"):
            try:
                a_f = float(a); b_f = float(b)
                ind, val, method_desc = tutor.integrate_definite(a_f, b_f)
                if val is not None:
                    st.write(f"Definite integral ≈ {val}  (method: {method_desc})")
                    # plot if matplotlib available
                    if HAS_MATPLOTLIB:
                        import numpy as np
                        xs = np.linspace(a_f, b_f, 501)
                        fnum = sp.lambdify(var, expr, 'numpy')
                        ys = fnum(xs)
                        plt.figure(figsize=(6,3))
                        plt.plot(xs, ys)
                        plt.title(f"Integrand on [{a_f},{b_f}]")
                        st.pyplot(plt)
                else:
                    st.error(f"Failed to compute definite integral: {method_desc}")
            except Exception as e:
                st.error(f"Invalid numeric bounds or error: {e}")

# -------------------------
# Entry point
# -------------------------
def main():
    if HAS_STREAMLIT and ('streamlit' in sys.argv[0] or '--streamlit' in sys.argv):
        # If running under Streamlit, call the app
        streamlit_app()
    else:
        cli_run()

if __name__ == "__main__":
    main()
