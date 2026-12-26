# Environment implementation status
Source: user-uploaded PYTHON-ARENA(1).md, especially lines 15–149 and 190–215.
This is a separately implemented simulator, not the official server or a verified equivalent.
Implemented: 60 Hz / 15 Hz, preparation and tank switching, six types, swept collision geometry, projectiles and reflection limits, simultaneous damage, pickup, kill rewards, shrinking zone and ranking. Public map and spawn states are caller inputs.
Unverified and explicitly not claimed: procedural maze generation from official seed; precise muzzle location (22 chosen as provisional); exact collision solver order/tolerance; angle wrapping; cooldown edge ordering (10 ticks per document approximation); projectile age and reflection near moving storm edges; same-frame bullet/storm attribution; official PRNG/tie breaks; exact observation schema including rules.version and color encoding; resource sandbox/timeouts. An 8-collision numerical guard is provisional. Need official replay maps and controlled actions to calibrate.
The documented replay is 15 Hz and quantized. It does not contain full per-tick actions; therefore replay alone cannot prove exact 60 Hz parity. Keep uncertain rules separate; never train or label this as official-equivalent without evidence. No official submissions or passwords stored.
Run: python -m unittest discover -s katatank -v
KataGo integration not yet implemented: original cpp and python files unchanged.
