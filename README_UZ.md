# Terimchiga yordamchi robot — simulyatsiya va kod (o'zbekcha qo'llanma)

Paket robotni, omborni va odamlarni o'z kompyuteringizda ishga tushirib ko'rish uchun mo'ljallangan.
Ichida kod, modellar, kalibrlangan parametrlar, maqola qoralamasi va hozirgacha olingan natijalar bor.

**Paketda yo'q narsalar:**
- 144 sessiyali dataset — hajmi katta, shuning uchun Zenodo'da alohida saqlanadi (1215 ta yopiq sikl epizodining ko'rsatkichlari esa `results/eval/` papkasida): https://doi.org/10.5281/zenodo.24678452
- Odamlarning kiyimli 3D modellari (`models/people/meshes_v2`) — birinchi ishga tushirishda avtomatik yaratiladi.
- YOLO11n-pose skelet modeli (Ultralytics, AGPL-3.0 litsenziyasi) — `scripts/get_yolo_pose.sh` uni yuklab, ONNX ga o'giradi.

## 1. Talablar
- Ubuntu 22.04, ROS 2 Humble (desktop), Gazebo Classic 11.
- Videokarta majburiy emas: skelet modeli (YOLO11n-pose, ONNX) protsessorda ham ishlaydi.

Kerakli tizim paketlarini o'rnating:
```bash
sudo apt update
sudo apt install ros-humble-desktop ros-humble-gazebo-ros-pkgs gazebo build-essential cmake python3-venv python3-pip
```

## 2. Paketni joylashtirish
Papkani istalgan joyga yuklash mumkin: skriptlar uni `PF_ROOT` orqali topadi, u avtomatik ravishda repozitoriy papkasiga teng bo'ladi.
```bash
git clone https://github.com/bek9535dev/pf-picker-assistant.git && cd pf-picker-assistant
export PF_ENV_FILE=$PWD/env_local.sh      # ROS 2 apt orqali o'rnatilgan bo'lsa (env.sh — micromamba uchun)
```

## 3. Python muhiti
`--system-site-packages` bayrog'i kerak, chunki ROS 2 ning `rclpy` kutubxonasi tizimda turadi.
```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/get_yolo_pose.sh                # skelet modeli (bir marta)
```
**Muhim:** terimchi holati modeli `scikit-learn` ning aynan 1.9.1 versiyasida saqlangan. Boshqa versiya bilan model ochilmasligi mumkin.

## 4. Gazebo plaginlarini yig'ish
Uchta plagin bor: odamlarning harakati, lidar va kameraning burilish-egilish boshqaruvi.
```bash
source /opt/ros/humble/setup.bash
cd plugin && mkdir -p build && cd build && cmake .. && make -j4 && cd ../..
```

## 5. Ishga tushirish: robot, ombor va odamlarni ko'rish
```bash
./scripts/run_demo_gui.sh PROPOSED E1 S1 202 300
```
Argumentlar tartibi: `usul  muhit  ssenariy  seed  soniyalar`.

**Birinchi ishga tushirishda** odamlarning kiyim kiygan 3D modellari yaratiladi, bu 1–2 daqiqa olishi mumkin. Keyin Gazebo oynasi ochiladi.

**Oynada nimalar ko'rinadi:**
- ombor;
- terimchi va uning hamkasblari;
- 2D lidar va burilib-egiladigan RGB-D kamerali robot.

Dastlabki 30 soniya — tanishish bosqichi: kamera terimchini o'rganadi. Shundan keyin robot ergashishni boshlaydi. Epizod oxirida terminalga natija JSON ko'rinishida chiqadi: muvaffaqiyat, to'qnashuvlar, boshqa odamga ergashgan vaqt va boshqalar.

**Kompyuter sekin ishlasa:** `GZ_RTF=0.5 ./run_demo_gui.sh ...` — simulyatsiya sekinroq yuradi, lekin natija to'g'ri bo'ladi.

### Sinab ko'rish uchun variantlar
| Nima | Buyruq |
|---|---|
| Ideal identifikatsiya (yuqori chegara) | `./run_demo_gui.sh ORACLE E1 S1 202` |
| Taklif qilinayotgan tizim | `./run_demo_gui.sh PROPOSED E2 S2 203` |
| Kiyim rangiga asoslangan bazaviy usul | `./run_demo_gui.sh APP_REID E2 S2 203` |
| Hamma bir xil forma va bo'yda (eng qiyin) | `./run_demo_gui.sh PROPOSED E3 S3 204` |

**Muhitlar:**
- E1 — javon qatorlari va yo'laklar;
- E2 — eshiklar bilan bog'langan uch xonali ombor;
- E3 — ustunli ochiq zal, palletlar va gondola javonlari.

**Ssenariylar:**
- S1 — har xil kiyim;
- S2 — forma;
- S3 — forma, bir xil ko'rinish va bo'y.

**Usullar:**
- PROPOSED — taklif qilinayotgan tizim;
- NO_SKEL, RULE_INTENT, NO_HOLD — ablatsiyalar;
- APP_REID, BOOST, POS_GATE — bazaviy usullar;
- APP_REID_REJ, BOOST_REJ — rad etish (abstention) imkoniyatli bazaviy usullar;
- ORACLE — ideal identifikatsiya.

## 6. Grafik oynasiz tez sinov
Gazebo'siz, oflayn simulyatorda (bir necha daqiqa) ishga tushiriladi. Bu oflayn sinovda robot terimchini haqiqiy holatidan biladi (ideal identifikatsiya): u navigatsiya va xulq-atvorni tekshiradi, identifikatsiya modelini emas.
```bash
source env_local.sh && cd v2
PF_ENV=E1 python sim_offline.py S1 202
```

## 7. Papkalar
| Papka | Ichida |
|---|---|
| `v2/` | Barcha kod. Asosiy fayllar: `runner.py` (yopiq sikl), `identity.py` (identifikatsiya modeli), `picker_state.py` (terimchi holati), `nav.py` (2-algoritm, navigatsiya), `behaviour.py` (1-algoritm, xulq-atvor), `people.py` (odamlar modeli), `envs.py` (omborlar) |
| `data/v2/` | Kalibrlangan parametrlar (`identity_model.json`), terimchi holati modellari, statik xaritalar |
| `models/` | Ombor obyektlari, harakat-kaptura kliplari, YOLO-pose modeli |
| `plugin/` | Gazebo plaginlarining manba kodi |
| `results/` | Natijalar: yopiq sikl (`eval_*.csv`, epizodlar bo'yicha `eval/`), sezgirlik tahlillari (`sensitivity_*.csv`), ochiq sikl (`replay/`), chegara tanlash (`tune/`), kalibrlash, `EVAL_PROTOCOL.md` |
| `analysis/` | Sezgirlik tahlillari, posterior kalibrlash, tanlash og'irliklari |
| `figures/` | Maqola rasmlarining skriptlari, PNG va CSV ma'lumotlari |

## 8. Muammolar bo'lsa
- **"Address already in use" yoki Gazebo ochilmasa:** `killall -9 gzserver gzclient`, keyin qayta urinib ko'ring.
- **Odamlar ko'rinmasa:** plaginlar yig'ilganini (4-qadam) va `GAZEBO_PLUGIN_PATH` to'g'riligini tekshiring.
- **`walk.dae` topilmadi:** `ls /usr/share/gazebo-11/media/models/walk.dae` — bu fayl Gazebo bilan birga keladi.
- **Xatolar matni:** `/tmp/pf_demo_gzserver.log` va terminal chiqishi. Xatolarni menga yuboring, tuzataman.
