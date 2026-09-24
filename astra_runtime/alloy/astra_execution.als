sig State {}
one sig Load,Validate,Allocate,Bind,Execute,Synchronize,Verify,Release extends State {}
fact Ordered { Load->Validate->Allocate->Bind->Execute->Synchronize->Verify->Release in ^(State->State) }
