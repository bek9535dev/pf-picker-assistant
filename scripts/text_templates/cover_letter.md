Dear Editor,

We are pleased to submit the manuscript entitled **"Following the Assisted Picker among Identically Dressed
Co-Workers: Probabilistic Identification, Hold–Follow Behaviour and Active Pan–Tilt Sensing for a Picker-Assistant
Robot"** for consideration as a research article in *Sensors* (Section: Sensors and Robotics).

Robots that accompany order pickers in warehouses must recognise the person they assist although co-workers often wear
the same uniform and may have the same body height, should not move each time the picker shifts a little at the shelf,
and must keep the picker in view while standing still. The manuscript addresses these requirements jointly with a
low-cost sensor set—a planar 2D LiDAR on the base and an RGB-D camera on a pan–tilt head:

1. a probabilistic identification model that turns the motion signature of each tracked person (cruise walking speed
   and step length measured from the leg oscillation in the laser scan, selected from five candidate features) into
   calibrated likelihood ratios, fuses them with body height and clothing colour from the pan–tilt camera and with a
   tracker prior calibrated from the identity swaps of the laser tracker, and withholds the decision while the identity
   is ambiguous;
2. a hold–follow behaviour with active gaze control (Algorithm 1);
3. a local navigation algorithm for narrow aisles with prediction-based speed limiting and a passability-aware hold
   pose (Algorithm 2);
4. the architecture that connects them in ROS 2, an open ROS 2/Gazebo benchmark and a labelled dataset with three
   scenarios of increasing appearance similarity.

In @N_TOTAL@ closed-loop episodes with paired statistical tests, the proposed system followed a co-worker during
@WRONG_P_MD@% of the episode time against @WRONG_BASE_RANGE_MD@% for three baselines that represent recent identification
principles, was without a target for @LOST_P@ s per episode instead of @LOST_BASE_RANGE_MD@ s and kept the picker in the
camera image @INVIEW_P@% of the time. The manuscript also reports openly what did not improve: the success rates did not
differ significantly, waiting during ambiguity slowed the task, and the hold–follow rule did not reduce the motion of
the base at the pick locations. All data, code and scripts that reproduce every number, figure and table are made
available.

The manuscript has not been published previously and is not under consideration elsewhere. It extends our earlier
short communication in *Al-Farg'oniy Avlodlari* (2026, 1(3), 75–82, doi:10.5281/zenodo.24184033), which is cited and
from which the present work differs in the identification model, the behaviour with an active camera and the local
navigation; no text, figure or result is reused. All authors have approved the manuscript and agree with its
submission. The authors declare no conflicts of interest. Generative AI (Claude, Anthropic) was used to assist with
programming and language editing, as disclosed in the Methods and Acknowledgments; it was not used to generate data or
results.

Suggested reviewers (experts in person following and target identification, with no conflict of interest; contact
details to be completed from their institutional pages):

1. Dr. Kenji Koide — National Institute of Advanced Industrial Science and Technology (AIST), Japan — laser- and
   vision-based person identification for person-following robots.
2. Prof. Junaed Sattar — University of Minnesota, USA — person-following robots (survey in IJRR 2019).
3. Prof. Mun-Taek Choi — Sungkyunkwan University, Republic of Korea — target identification among people of similar
   appearance.

Sincerely,

O. U. Asqaraliyev, A. A. Abdumalikov and Q. K. Norqo'ziyev
(corresponding author: Q. K. Norqo'ziyev, e-mail to be completed)
