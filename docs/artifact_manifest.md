# Artifact manifest

SHA-256 values below were calculated locally for Phase 12. Local artifacts require authorized access. Fingerprints identify exact bytes from this workspace. A rerun can yield different bytes, particularly for GPU reconstructions and timing records. Use the metric comparisons and expected dimensions in the [reproduction guide](reproducibility.md) to assess a rerun.

## Upstream sources and exact inputs

| Project | Recorded upstream Git revision | Checkpoint |
|---|---|---|
| Real-ESRGAN | `a4abfb2979a7bbff3f69f58f58ae324608821e27` | [x4plus release v0.1.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) |
| SwinIR | `6545850fbf8df298df73d81f3e8cba638787c8bd` | [Classical DIV2K SwinIR-M x4 release v0.0](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) |
| ZSSR | `d2948526fde799a0c111469b78cd9e1b8659cb0f` | Methodological reference. The ZSSR-inspired project CNN trains locally. |

The source JPEG is the exact Instagram-derived file used for the case study. Its public acquisition route is pending. The original high-resolution capture and Instagram preprocessing parameters are unavailable. The archived prediction and training artifacts exist locally and are absent from a fresh clone.


## Local input and weights

Ignored. Contains the authorized JPEG, the two release checkpoints, and locally trained CNN checkpoints.

| Path | Bytes | SHA-256 |
|---|---:|---|
| `originals/cappadocia_original.jpeg` | 234198 | `69086e4521e80fddc740d577eef7cdde4bb64fcaa50c8c6130848d818c8afb3b` |
| `models/bootstrap/replicate_01.pth` | 906721 | `211d0c4387591affd3a1c8353f1704090165feff95bc2cb105eb2dec2c287b3c` |
| `models/bootstrap/replicate_02.pth` | 906721 | `561594048b2c8dcac98cc76ea1b8d7eb8d690fdddb9b2879d2bc728b181892e8` |
| `models/bootstrap/replicate_03.pth` | 906721 | `a34251da84f1772d1cf7515040277cf675c1ae726d84c341c905c6a5ab6fad94` |
| `models/bootstrap/replicate_04.pth` | 906721 | `bad0c3952b6805aa8ea1a2976dfa8ad648a25162ba7ebba663f6f99345ffd6ec` |
| `models/bootstrap/replicate_05.pth` | 906721 | `26c05a72fba59da5c2ebfe9744db006cbce414372ecc149595440aac642d48ed` |
| `models/bootstrap/replicate_06.pth` | 906721 | `9e7ab997db33d9854af0a2fa86331c25a4252f8e0a1f0973674c7b4394666bbb` |
| `models/bootstrap/replicate_07.pth` | 906721 | `2c5f7663ac2447f32e6951bea50b7b28d3e0a0066a5d3b2c93c2fbccfddd6cc8` |
| `models/bootstrap/replicate_08.pth` | 906721 | `e3ebba2fc750bea7c7360855c30053dd09d8ac9bab20c4beb103bf4f5251845d` |
| `models/bootstrap/replicate_09.pth` | 906721 | `4066c415661b5651b54ac28a423db40956585ee4232f33d1aed71170624ef20f` |
| `models/bootstrap/replicate_10.pth` | 906721 | `727bd51d6feb6839dead0d63964809cde9970f7916f000fb1bb732ffa25249e1` |
| `models/RealESRGAN_x4plus.pth` | 67040989 | `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` |
| `models/SwinIR_classical_x4.pth` | 59611499 | `129dc773ba2d4c07f3eb0bb116fbe692011b7cc072d9ca12797cd3748198610a` |
| `models/zssr_controlled.pth` | 906787 | `4e8cb8680956ed67560cf9cc881804538a108476b5b16b25c3425612db677425` |
| `models/zssr_full.pth` | 906655 | `0bff1b09e785a4c56ac16d85c5260982363a5ef12aea8b58c59e1fd3e0c570c0` |

## Local image and array outputs

Ignored. Contains the preliminary degradation, full and controlled reconstructions, bootstrap PNGs and arrays, and the two archived float32 calibration arrays.

| Path | Bytes | SHA-256 |
|---|---:|---|
| `degraded/synthetic_lr.png` | 101976 | `9547da6699bfbaff4a870fc5bfa529bce604bf94897c4d694ed79cc0f50f6a36` |
| `outputs/bicubic/cappadocia_bicubic_4x.png` | 7641985 | `c6dbd5fb48749945790f9227c5150c3f7601ed15bc519fdf57584b895a092be1` |
| `outputs/bicubic/controlled_bicubic.png` | 707998 | `0e965e1c61be3aebb5523868dfc10689741c37e8cc76e1168202901306c67a00` |
| `outputs/bilinear/cappadocia_bilinear_4x.png` | 6644846 | `8d8d082745d3f4b34b6202d34fd2802e806e24e72b6828985e4b4a49098830bd` |
| `outputs/bilinear/controlled_bilinear.png` | 646553 | `7bada650cb1eb5365663ec1d565babc94497ab6556cd6f013606c10aa5e62efb` |
| `outputs/bootstrap/bootstrap_ensemble_mean.png` | 877361 | `8130e6316a84ab992861069c35bc4aa18dab42e22e681c98e116d9e43583f9fd` |
| `outputs/bootstrap/pixel_reconstruction_error.npy` | 9123968 | `6c69a1559a0c836143af843c8897e11d0899cfad3778bd903ec650ef48237f21` |
| `outputs/bootstrap/pixel_standard_deviation.npy` | 13685888 | `c846a4e2c356e2c4346b3f0bc0c07b6ecff455cb392a218da6fe8d65a04a87d5` |
| `outputs/bootstrap/replicate_01.png` | 838783 | `0fad5971b13bbe81979d7fe2b0c1b4e980f9e38ace02a237b53a708b4af4ac98` |
| `outputs/bootstrap/replicate_02.png` | 859167 | `b76cdeb831046cc4f9e299cb9adba9a768e9eb9a99f1e63e67a9d6edbbd699b6` |
| `outputs/bootstrap/replicate_03.png` | 930880 | `ffd8aef3d171d1eda4bf6567386b4493c2a2124f9a3c4c3e9cadf2ae6d4957f5` |
| `outputs/bootstrap/replicate_04.png` | 932768 | `c9dec0ba3203acbd860947d35354850cfaca073cacf1db3e96305ffe967d2db6` |
| `outputs/bootstrap/replicate_05.png` | 949987 | `f32580dfd83c01518bdcf118f64f2fcae140134f411b6264ee51fd36d8fcd979` |
| `outputs/bootstrap/replicate_06.png` | 908640 | `aa1b6b27f8128adc9683cd087ca04ae151e1266bfae5b0db199015a305d3ad5d` |
| `outputs/bootstrap/replicate_07.png` | 939000 | `3992e17a13e065ac21f8b50cae631532716c9fa067a60074d35d8505a67ea2d4` |
| `outputs/bootstrap/replicate_08.png` | 835114 | `29cf60bf2e54a60d6cd66c9c1fe28f291e9d3f0049e3216d7a5627cd3be6ebd4` |
| `outputs/bootstrap/replicate_09.png` | 836182 | `885ee7c551bd97a8ac4877686caccfa05a2c649686ea68b97345fcc8ec661c69` |
| `outputs/bootstrap/replicate_10.png` | 834751 | `6549b23512960565d0a5c9b694965125ad6d52bfc3cf1196d6c1f0b442e71e4d` |
| `outputs/calibration/M1_bootstrap_heldout_predictions.npy` | 13685888 | `0e9b22ee565d8912f5580e88df793649c13fc967a5240166a03be19c4b36d05a` |
| `outputs/calibration/M2_combined_heldout_predictions.npy` | 13685888 | `53a648643e9e82b95c709c38b918eff5e5fe5a1ba5695bda026a5d7b8cf2a8fe` |
| `outputs/controlled_exact4x/bicubic.png` | 700475 | `468a78590dccea2dbdf66d0abcbdf747afeb8dcaf27c121ba2399f85a92f143c` |
| `outputs/controlled_exact4x/bilinear.png` | 622038 | `245c4d3e24959ce0dc4dc6ff46128c2ba82ecccd551c2ace9ff1baf4761f67e6` |
| `outputs/controlled_exact4x/degraded.png` | 102131 | `e2b3064ea7979b1b9faa1a916c1fe35ab7dbc84337989cab9e867a1568442557` |
| `outputs/controlled_exact4x/lanczos.png` | 756394 | `e0a9d450d35932eaa8b502088b5086635b0940c1efdd24ebeb6221ab33320529` |
| `outputs/controlled_exact4x/nearest.png` | 155301 | `e0375e990e4946566a82909bdd5832a78e797b9d5161e51b33c9707635b2c74c` |
| `outputs/controlled_exact4x/realesrgan.png` | 1287235 | `97eee7e843b1b93ea61752afe80b56249c7fa2cc2e540d1d8467575d4c731f1c` |
| `outputs/controlled_exact4x/reference.png` | 1077000 | `256bafb3df2935751f201335a80023d21d99a706a44dccb569a2922d9126937d` |
| `outputs/controlled_exact4x/swinir.png` | 924726 | `4d17ae191581d483703cbe22e0aea597ffec3bd9e3780eb45654a8bacb18b6ce` |
| `outputs/controlled_exact4x/zssr.png` | 937167 | `d1c0c345f4f4480814269ed3d2907f7347d35f1cc89b220ef16a6612644741d3` |
| `outputs/lanczos/cappadocia_lanczos_4x.png` | 8399838 | `c02146f7ee8b00963e82e682b0b930e9c5fb2e043c18ec15e57d0c81488e7dfb` |
| `outputs/lanczos/controlled_lanczos.png` | 763233 | `d3638b652db8a97bf339bb886021c190e72163448bf7d8363676b57bc3e0594c` |
| `outputs/nearest/cappadocia_nearest_4x.png` | 1615951 | `280ed62605e0d6d7f79f57cf3ef0789257e5febd66ea8a7b78fa1717b6d649a1` |
| `outputs/nearest/controlled_nearest.png` | 155068 | `7c10f588bbebf420c06d98e630b940436bfd9816d8a75e79190245f6a56285b0` |
| `outputs/realesrgan/cappadocia_realesrgan_4x.png` | 18623521 | `fe9fda89b7c7bfddec7c5d00b5a434790ec1ea7a25ca4aa8d050c4be1802bad6` |
| `outputs/swinir/cappadocia_swinir_4x.png` | 11000690 | `5fc7c137639f565a357f80ad81d80d798651e5367d190727141de925008d0d6a` |
| `outputs/zssr/cappadocia_zssr_4x.png` | 9377615 | `1dd051a71473742bb508c7c068f76cc26d2c1f7c8dc498f068a89017c84aad8c` |

## Historical and publication graphics

Historical graphics are tracked. Phase 12 revisions are in separate phase12 directories.

| Path | Bytes | SHA-256 |
|---|---:|---|
| `figures/01_rgb_histograms.png` | 75798 | `8487b1fb6e1d46304698db325d1da70fbc666a9eac98cdf874b1c6bc59e4224c` |
| `figures/02_spatial_autocorrelation.png` | 136637 | `1d2e891346ed36eb3e5edc8881312297973dcc22b5723dfabc9a80af740ae974` |
| `figures/03_gradient_map.png` | 4805819 | `ed62ced6b232fca3ed53d9642edec7e0d048ade2ce56bedb14a73a2d7c92ce92` |
| `figures/04_local_variance.png` | 954609 | `5f2e7ac09dec9f13b1bd9ecd7083d94167e07369673aee7a6ab7150798b9f243` |
| `figures/05_bootstrap_variability.png` | 4798406 | `b0e3a3fa5c07c42e59939cab62070f3206ebe25e31dbaad52c9dbb3bb86ef3ae` |
| `figures/06_bootstrap_error.png` | 5560326 | `d06501349a49e052c206172dcece7620eec9164ed0a485d3947b8cca1fe59bae` |
| `figures/07_bootstrap_performance.png` | 107115 | `7fa3da551cd290a664a91330d1b4256c788ddba3c319f3a5e2b5f99280821b74` |
| `figures/08_variability_error_relationship.png` | 332007 | `98ab370d7f93ca664d17270ffb721596bf6e83dcd4ad1ee3122987d54268270d` |
| `figures/09_error_by_decile.png` | 121268 | `f5ef80f07ca69635a0ddc500091af02d061a6bc15e74008bab741c4d79a0d668` |
| `figures/10_bootstrap_convergence.png` | 816430 | `57e100232face7299ad52138a4533c72803ec9b82a29ac7dcd493cfefdba78fe` |
| `figures/11_observed_predicted_error.png` | 280050 | `97a33b281db31ab713de57d9c3d7821df7e3f1b310cb7b6ce0d6e20da053fc57` |
| `figures/12_quantile_calibration.png` | 170658 | `fde4bb95772ff4665cdeeaf51271623d3f3d7b0fcceabd35a202d4ed0269b265` |
| `figures/13_spatial_reliability_map.png` | 3618356 | `00986bf7eda5aa8a9030312e0846458f00fc14c39b444128d6510adb8f2b36df` |
| `figures/14_spatial_coverage_failures.png` | 1790429 | `d0664cf85258da44c1dab1c292d22862e97eaf2d8d61227e31b7a6badcbbc0e8` |
| `figures/15_model_comparison.png` | 100486 | `3c25289ad4f80ff4edeec1f7085905768e8217adb83926dbd577509b5ce30d21` |
| `figures/16_quantile_loss.png` | 113935 | `c515810e57a7b9c69180a71d5449c2cdddd95798e588b1494dc338433dc2c277` |
| `figures/17_coverage_sharpness.png` | 128072 | `ea76d47691361894dd105424818a46dd4b8fee956cefb390da7f6e2075d9fcf1` |
| `figures/18_spatial_sensitivity.png` | 117639 | `7009aec2103f13a3362db72a30437c3ce58941cd23ff41f8136250b73cf845d6` |
| `figures/19_regional_calibration.png` | 173865 | `d2c15febf8beb5857586146904d79f0d798898b2dbe02d9239470313601d2f24` |
| `figures/phase12/07_bootstrap_performance.png` | 118407 | `1f24e5cb8dd6cd06d3bc9b0f4ace98c7c02b41cba6cc90c5da93400242ee893e` |
| `figures/phase12/09_variability_quantile_groups.png` | 141075 | `77ed9706c61b48070c5e8b125c6c9e43c0fa582cec4ce8d3b5a5e5156c358058` |
| `figures/phase12/13_predicted_upper_error_quantile.png` | 3943549 | `55f9cc75c635a68e6e3bb7c602bcc472ce7bd5ef8c1065571712010390cdfba2` |
| `article/visuals/01_full_image_comparison.png` | 3363557 | `1750dc95aa1b2df5dcd40bb5732ed04cccbf6615f878848b23724c07a250efb5` |
| `article/visuals/02_left_balloon.png` | 900491 | `0b60064e25506f8b8ac1273fa1a4d8d6f567385f89eebe220b081cf83a1ab6e2` |
| `article/visuals/03_central_balloon.png` | 849913 | `263520af1ca47432d9d514b5eef7ff00897583a1ef8dec5cf6f4cc7f760d1593` |
| `article/visuals/04_upper_balloon.png` | 707752 | `c681f623e7e4e79dca50a2d9459eb4251d454c558b18606f91071f22b026076a` |
| `article/visuals/05_rocky_landscape.png` | 2533066 | `4d81f9f31108091661029561cdb46b169bc32f5ba0fecab7a3e7c418dc695ee4` |
| `article/visuals/06_sky_clouds.png` | 1059380 | `abfcdcdec795949c68f18da026d6899e2eff27c75aa1f824133ca448588ebd57` |
| `article/visuals/phase12/01_full_image_comparison.png` | 3366674 | `f3b85a3d56ba1311b955ea0cadd33506444fba10927279cc0a4ee6524d74426b` |
| `article/visuals/phase12/02_left_balloon.png` | 903476 | `edab7eb2a5de95603ce2d078cbc9854d0d093754c10f3c9176486bab4773c557` |
| `article/visuals/phase12/03_central_balloon.png` | 852985 | `2c4e08dc89d26d7fe4cc023f77a40fefcefcd4037275baa02fdb8769441808c5` |
| `article/visuals/phase12/04_upper_balloon.png` | 710004 | `3ea6ede995acc7b092e984738f6ad8e948139efe901fe4d24eca7bb0985bf01f` |
| `article/visuals/phase12/05_rocky_landscape.png` | 2535313 | `668508c1ae61d063704613cf385c29365fceb01160eb2686a9c7e6a6db068229` |
| `article/visuals/phase12/06_sky_clouds.png` | 1062725 | `c1fda26c6676cefca44cb345d7a6ff2bdf45ce2309b27255af42a1d12fcb7ef1` |

## Historical metric records

Tracked. Phase 12 retained all recorded metrics byte for byte.

| Path | Bytes | SHA-256 |
|---|---:|---|
| `metrics/bootstrap_convergence.csv` | 1468715 | `b7961510603d477216215da841f21ce45aacacf1582a3817f5398055751c1b32` |
| `metrics/bootstrap_replicates.csv` | 1716 | `af96a453f7f77de77507f50a2c3c6a6d15b9754f58d37629b24c29fb4b1fce0c` |
| `metrics/bootstrap_sampled_blocks.csv` | 9814 | `6bffbd802feb01e2f6839e59c55a342d1b2feb60005248bdd19ff2962b7efbfc` |
| `metrics/bootstrap_summary.json` | 778 | `27a8bc8d381e4903a86929c76f51728f6d2d90c477688299e512d674185269da` |
| `metrics/bootstrap_training.csv` | 850284 | `84ad15f8908cae77813f62e92c229d393928cd27b86cadbda6d4b70a83b60588` |
| `metrics/border_sensitivity.csv` | 431 | `e1df28ff57aeb867acaada45daa911a8aeee3d7f3cf611a6576becc2bd2799ed` |
| `metrics/classical_interpolation.csv` | 543 | `c571a9937104143d12d52f05310885b52d092f24f6f6f61e243c23e8cf96bb3b` |
| `metrics/controlled_exact4x.csv` | 728 | `8abdc461b5f822b42764e9d1b9c8001f8abf604a739d6bc7c1c1ed2b266eb142` |
| `metrics/cuda_validation.txt` | 322 | `91fbe3ada6cb69cd52facbb3c982e0d8bf47f52951dc2ab043dc0a0f5ca6fa4c` |
| `metrics/dependency_validation.txt` | 64 | `6326999b2d47daff6338070efad9139a62dd802f33019eab621859ade33fc907` |
| `metrics/interval_coverage.csv` | 2032 | `14159368d4e85fc49320aeb580210413137d975c834c84aa1670fc1d7df6556a` |
| `metrics/original_profile.json` | 399 | `4b85bbd854ecf43bc5ba859bbc61cccd6e4e54f54d65fa36421fd5767cc8603d` |
| `metrics/quantile_loss.csv` | 704 | `30dde7b73ca4a30a897005dece826c07becf670e0a9e0948d0f1dd1249f52631` |
| `metrics/realesrgan_inference.json` | 823 | `7cc35377aff74a8d2b8ebac3255a848cf66c9cfa096bd10d42bcb343db1611b3` |
| `metrics/realesrgan_model_hash.txt` | 361 | `4b4cdcfaf0fc36d5de8b1fb8aadba1b6fe4a1c9ed003aee955a21adf54caa1cd` |
| `metrics/regional_coverage.csv` | 15532 | `6f182c74323cfaed0fe33de1ff175270cb55cd1d14d3382e75a0fe1a3a4c1bec` |
| `metrics/rgb_statistics.csv` | 275 | `edb105ff74a9980ce6af1eed44b1b610f31c4c62f0deca8ccdc3e54c8f63a916` |
| `metrics/robustness_model_comparison.csv` | 6340 | `f51b19a048798340a7c1a3a67de2ac0d5f2e62d90f7cfd580ca0260e06be32bf` |
| `metrics/robustness_summary.json` | 2628 | `5cf05a60a9b781d5b16ecfc02b0a2b5d38c70058628253a43c1e2fcca8fb99ab` |
| `metrics/spatial_autocorrelation.csv` | 321 | `d4b22fd0472f77b633a01c3ba55b824b344de985ad3c325e775de7f5e833e39e` |
| `metrics/spatial_block_validation.csv` | 3506 | `d76fe60a6fe698255b5d2a03b1e163e484a6f10d130bfbbae90b2af4f7359dd4` |
| `metrics/spatial_correlations.csv` | 375 | `8f29e42780691be1bb3755b0bd802de8bfaddc0afedb566b9b91c4ebc35c7ad4` |
| `metrics/spatial_regression.csv` | 1947 | `2f167b72fb50ba12850dc270223a00310f1b4cdb68004c632786d3eeb1c93b9c` |
| `metrics/spatial_sensitivity.csv` | 41079 | `4ebb697966538d09749ad477e90323196e6ce170ee731566a774d73cd2da6a71` |
| `metrics/structural_statistics.csv` | 230 | `521ee32e09ba0bbead90bd33393b3900c884601a6b6150ab83c40c7bcfd507b0` |
| `metrics/swinir_controlled_exact4x.csv` | 241 | `80bf839085ae3a55d7220525318484dfb3c785b87747e32ee62ea87ff2482145` |
| `metrics/swinir_inference.json` | 772 | `889afb2d61b83934657a847035ae9a1e3f626102fc657db57399692b9cf67b25` |
| `metrics/swinir_model_hash.txt` | 66 | `b60efdc3651adc9defd5a8e3376ad135081ed13378103ff91d8fed6527641b3f` |
| `metrics/uncertainty_calibration.csv` | 15145 | `60c846017a948a1d11abf0ecac687a7d6b51e4e70ba79351b3ca80e6e94550b2` |
| `metrics/variability_deciles.csv` | 1233 | `caa49d2a625b19ee824385ed8fcf80d2cffd593ec7233640fc00d411c133673f` |
| `metrics/zssr_configuration.json` | 621 | `5f4653376acf941450258bc1c72363bce1a9816891b0f07596a0f0153f782fef` |
| `metrics/zssr_controlled_exact4x.csv` | 273 | `e725a5b39ee3b2992415bd9ef4fbe04d9593d8df81d83acc328d6c5dcc7bcbbc` |
| `metrics/zssr_controlled_training.csv` | 98872 | `d46a70cbd19d9aedb51f2701d5b26d2cf44113659a3858850c782d19e63e4435` |
| `metrics/zssr_full_training.csv` | 98797 | `fa0b20e51e38d943592e5ef490088e8eb29cb721db5f6326721d3649aef71ef6` |
