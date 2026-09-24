sig TensorId {}
sig Tensor { id: one TensorId, dims: some Int, bytes: one Int }
fact { all t: Tensor | t.bytes >= 0 }
assert NoDuplicateIds { all disj a,b: Tensor | a.id != b.id }
check NoDuplicateIds for 20
