//! struqture. Its coefficients are CalculatorComplex, which also allow symbols, its product
//! takes both operands by value, and it has no commutator and no type for a product of
//! single strings with a phase in the operator itself, so strings are sums of one term.

use harness::{one_term, Session, Term, Terms, ZERO_TOL};
use qoqo_calculator::CalculatorComplex;
use struqture::prelude::*;
use struqture::spins::{PauliOperator, PauliProduct, SinglePauliOperator};

fn build(ts: &[Term]) -> PauliOperator {
    let mut op = PauliOperator::with_capacity(ts.len());
    for t in ts {
        let mut product = PauliProduct::new();
        for (q, c) in t.label.bytes().enumerate() {
            product = match c {
                b'X' => product.x(q),
                b'Y' => product.y(q),
                b'Z' => product.z(q),
                _ => product,
            };
        }
        op.add_operator_product(product, CalculatorComplex::new(t.coeff, 0.0)).expect("term");
    }
    op
}

fn terms(r: &PauliOperator, out: &mut Terms) {
    for (product, value) in r.iter() {
        let ops = product
            .iter()
            .filter_map(|(q, s)| match s {
                SinglePauliOperator::X => Some((*q, 'X')),
                SinglePauliOperator::Y => Some((*q, 'Y')),
                SinglePauliOperator::Z => Some((*q, 'Z')),
                SinglePauliOperator::Identity => None,
            })
            .collect();
        out.add(ops, *value.re.float().expect("number"), *value.im.float().expect("number"));
    }
}

fn main() {
    let mut session = Session::from_args();
    session.meta("crate 2.6.0", "one-term sum", "coefficients are CalculatorComplex, which also allow symbols");
    for p in session.take_points() {
        session.run_sums(
            &p,
            |ts, _| build(ts),
            |a: &PauliOperator, b: &PauliOperator| (a.clone() * b.clone()).truncate(ZERO_TOL),
            |a: &PauliOperator, b: &PauliOperator| {
                ((a.clone() * b.clone()) - (b.clone() * a.clone())).truncate(ZERO_TOL)
            },
            |r: &PauliOperator| r.len(),
            terms,
        );
        session.run_string(
            &p,
            |label| build(&one_term(label)),
            |a: &PauliOperator, b: &PauliOperator| a.clone() * b.clone(),
            terms,
        );
    }
}
