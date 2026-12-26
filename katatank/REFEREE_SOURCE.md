# Supplied calibrated referee
User supplied 1_work.zip. Its referee.c explicitly states it is a local calibrated implementation, not the private competition referee.
Vendor source archive contains exactly referee.c, referee.py, check_rules.py, verified using SHA-256 per file and Git blob SHA 8250cfa2b277200552a5b1e877679e600594cb14. No opponent source, account credentials or unrelated archive data uploaded.
Original archive has 4484 map/spawn records (2368/1052/1064 for 2/4/6); these are not included in GitHub. They are existing map samples, not a verified official generator.
Local verification: gcc -O3 -shared -fPIC; Linux library renamed libreferee.so to avoid Python import shadowing. Nine supplied rule tests passed. Three complete idle-agent games on data/2_0.gz, data/4_0.gz, data/6_0.gz ended at ticks 1662,1704,1576 respectively, all tied. These do not establish server parity or strength.
Preferred environment for future integration: native_arena.NativeArena; previous environment.py is archived as experimental reference only, not the selected physics.
NativeArena exposes cloning, simultaneous action advance, official-style observation and terminal scores. Existing Python Go training and C++ KataGo search are NOT yet wired to this adapter. No claim of trained AI.
Remaining: compare actual recorded transitions, handle missing per-tick actions, port game-specific state/search interfaces and NN input/output targets without replacing upstream architecture.
