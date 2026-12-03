//! zixy, complex coefficients. Its product and commutator merge equal operators; zeros are
//! dropped afterwards with its own function, inside the measured time.

use harness::{Session, Terms, ZERO_TOL};
use num_complex::Complex64;
use zixy::container::coeffs::traits::NumRepr;
use zixy::container::traits::proj::{Borrow, BorrowMut};
use zixy::container::traits::{Elements, RefElements};
use zixy::container::word_iters::term_set::{AsView, AsViewMut};
use zixy::qubit::mode::{PauliMatrix, Qubits};
use zixy::qubit::pauli::cmpnt_major::cmpnt::PauliWord;
use zixy::qubit::pauli::cmpnt_major::lincomb;
use zixy::qubit::pauli::cmpnt_major::term_set::TermSet;
use zixy::qubit::traits::PauliWordRef;

type Sum = TermSet<Complex64>;

fn paulis(label: &str) -> Vec<PauliMatrix> {
    label
        .bytes()
        .map(|c| match c {
            b'X' => PauliMatrix::X,
            b'Y' => PauliMatrix::Y,
            b'Z' => PauliMatrix::Z,
            _ => PauliMatrix::I,
        })
        .collect()
}

fn ops_of(vec: Vec<PauliMatrix>) -> Vec<(usize, char)> {
    vec.into_iter()
        .enumerate()
        .filter_map(|(q, m)| match m {
            PauliMatrix::X => Some((q, 'X')),
            PauliMatrix::Y => Some((q, 'Y')),
            PauliMatrix::Z => Some((q, 'Z')),
            PauliMatrix::I => None,
        })
        .collect()
}

fn main() {
    let mut session = Session::from_args();
    session.meta("crate 0.4.3", "PauliWord", "");
    for p in session.take_points() {
        let qubits = Qubits::from_count(p.n_qubits);
        session.run_sums(
            &p,
            |ts, _| {
                let pairs = ts.iter().map(|t| (paulis(&t.label), Complex64::new(t.coeff, 0.0))).collect();
                lincomb::from_vec_coeff_pairs(qubits.clone(), pairs).expect("qubits")
            },
            |a: &Sum, b: &Sum| {
                let mut r = lincomb::mul(&a.as_terms(), &b.as_terms()).expect("qubits");
                r.borrow_mut().drop_all_insignificant(ZERO_TOL);
                r
            },
            |a: &Sum, b: &Sum| {
                let mut r = lincomb::commutator(&a.as_terms(), &b.as_terms()).expect("qubits");
                r.borrow_mut().drop_all_insignificant(ZERO_TOL);
                r
            },
            |r: &Sum| r.len(),
            |r: &Sum, out: &mut Terms| {
                let terms = r.as_terms();
                for i in 0..r.len() {
                    let term = terms.get_elem_ref(i);
                    let (word, c) = term.unpack();
                    let vec: Vec<PauliMatrix> = (0..p.n_qubits).map(|q| word.get_pauli_unchecked(q)).collect();
                    out.add(ops_of(vec), c.re, c.im);
                }
            },
        );
        session.run_string(
            &p,
            |label| PauliWord::from_vec(qubits.clone(), paulis(label)).expect("qubits"),
            |a: &PauliWord, b: &PauliWord| {
                let mut work = PauliWord::new(qubits.clone());
                let phase = work.borrow_mut().assign_mul_unchecked(a.borrow(), b.borrow());
                (work, phase)
            },
            |r, out: &mut Terms| {
                let c = r.1.to_complex();
                out.add(ops_of(r.0.borrow().get_pauli_vec()), c.re, c.im);
            },
        );
    }
}
