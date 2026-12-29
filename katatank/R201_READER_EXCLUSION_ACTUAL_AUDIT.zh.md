# R201附：官方原shuffle恢复与排除实证

原官方 `16c74994afef323d2de715f671547410fe948504` 的 `python/shuffle.py` blob d5b9bb32db97719e0fb189c193bda89efbb05dc8；用户pristine 7c2d949c… / 当前候选b5be6dc…与实际留存learner f395066e…原文件blob均25c11680e0a61f47c3863e8ebf67464505d30cd1。旧R114精确恢复证据88e44a3c6334ab5901991ac4ea6c7070b7172011fa7be5ffd7c792e47c458141与R152独立漂移1c28375c80dd454353cc3a172c82d0d485fe51e59be8b453b78b2120b36d2d11原样保全。

独立以两个原始Git对象AST真实执行NPZ header读取、行计数与窗口控制流程，使用3个真实可读小NPZ及1坏header；仅顺序调用头函数替代多进程扫描。原 `get_numpy_npz_headers`、`compute_num_rows`、`compute_desired_num_rows`、`joint_shuffle_take_first_n` AST在这两对象不变。真实可读排除中间60行，旧物理挪走后脚本总70、范围[100,170]；新官方-exclude保可读，历史总130/排除60/可采70，范围[100,230]，真正选70且不采中间60。若60物理确实缺失，正确历史offset160、范围[160,230]。错误地同时保可读排除及加offset则[160,290]双计，原CLI未替用户自动防，skip-mtime不能替代-exclude。五项新增可信manifest边界负例实际拒绝，非宣称原 CLI 防篡改。

现有真实24 writer共2492实际copy，在本阶段全部在盘、无排除或缺失。原两版函数真实核：目标611、实际完整最近文件616、范围[1876,2492]且P2真实顺序eff02de0…一致；留存窗明示override全2492、范围[0,2492]、P2R真实顺序5c64d18a…一致。独立反事实排除旧净主动局39写出只作计数，即总2492/可采2453/仍range[0,2492]，**本轮实际训练未排除这些数据**，没有新学习或新游戏。当前Tank只调用原scalar window/原shuffle helper，直接读取NPZ未接新版完整exclude/缺失历史读入器；本轮没有遗漏数据，不能把候选实力表现怪罪此未接机制。

独立实际报告 SHA 7bc5b4784362918a65923d6f4ceea58e5c223c9e5947cd791892eadd9cc83d49。先保留遗传恢复证据，后续真实恢复路径需将物理仍有且排除的计历史/窗口（不采、不冒充新增credit）和物理缺失的历史offset独立入账、禁止重复计数、原真NPZ夹具与现所有24无排除真实顺序作正/负回归。不改变当前已冻结训练/评估或把reader修复当作胜率提高。
