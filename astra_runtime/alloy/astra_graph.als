sig TensorId {}
sig Op { inputs: set TensorId, outputs: set TensorId }
fact { all o: Op | some o.outputs implies some o.inputs }
