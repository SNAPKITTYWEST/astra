sig Node {}
sig Edge { from,to: one Node }
fact Acyclic { no n: Node | n in n.^(Edge.from->Edge.to) }
