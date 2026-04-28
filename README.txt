Eyes On The Power - Thermal Monitoring
ELEN 4998 Senior Design : E1
Marquette University

Team:
    Samuel Winn,        COEN
    Kaden Keller,       ELEN
    Danny Ryazanov,     ELEN
    Hubert Mendrycki,   ELEN

Author: Danny Ryazanov

------------------------------------------------------------
HOW TO RUN
------------------------------------------------------------

1. Make sure you have Python 3.10+ installed.

2. Open a terminal in this folder and install the dependencies:

       pip install -r requirements.txt

3. Run the program:

       python eyes_on_the_power.py

4. To test without hardware, leave the Source dropdown on
   "Simulation" and click Connect. A live thermal feed will
   start with a moving hot spot so you can see the GUI work.

5. To use real hardware, plug the Pi/ESP32 in over USB,
   click Refresh Ports, pick the COM port, and click Connect.

------------------------------------------------------------
FILES
------------------------------------------------------------
    eyes_on_the_power.py       main program
    dynamic_ratings_logo.jpg   sponsor logo (must stay next to .py)
    requirements.txt           Python dependencies
    thermal_log.csv            auto-created when you connect
