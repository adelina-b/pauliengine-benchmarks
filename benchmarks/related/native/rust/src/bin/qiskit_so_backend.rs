//! The Rust core of Qiskit's SparseObservable. compose() applies its argument first, and
//! the labels of Qiskit run from the highest qubit down, so they get reversed.

use harness::{one_term, Session, Term, Terms, ZERO_TOL};
use num_complex::Complex64;
use qiskit_quantum_info::sparse_observable::{BitTerm, SparseObservable};

fn build(ts: &[Term], n_qubits: usize) -> SparseObservable {
    let mut op = SparseObservable::zero(n_qubits as u32);
    for t in ts {
        let label: Vec<u8> = t.label.bytes().rev().collect();
        op.add_dense_label(&label, Complex64::new(t.coeff, 0.0)).expect("label");
    }
    op
}

fn terms(r: &SparseObservable, out: &mut Terms) {
    for term in r.iter() {
        let ops = term
            .indices
            .iter()
            .zip(term.bit_terms.iter())
            .map(|(q, bit)| {
                let pauli = match bit {
                    BitTerm::X => 'X',
                    BitTerm::Y => 'Y',
                    BitTerm::Z => 'Z',
                    other => panic!("not a Pauli term: {other:?}"),
                };
                (*q as usize, pauli)
            })
            .collect();
        out.add(ops, term.coeff.re, term.coeff.im);
    }
}

fn main() {
    let mut session = Session::from_args();
    session.meta(env!("QISKIT_COMMIT"), "one-term sum", "");
    for p in session.take_points() {
        session.run_sums(
            &p,
            build,
            |a: &SparseObservable, b: &SparseObservable| b.compose(a).canonicalize(ZERO_TOL),
            |a: &SparseObservable, b: &SparseObservable| (b.compose(a) - &a.compose(b)).canonicalize(ZERO_TOL),
            |r: &SparseObservable| r.num_terms(),
            terms,
        );
        session.run_string(
            &p,
            |label| build(&one_term(label), label.len()),
            |a: &SparseObservable, b: &SparseObservable| b.compose(a),
            terms,
        );
    }
}
