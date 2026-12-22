# PersonalStudio ka pehla project

Ubuntu mein [Quickstart](../../QUICKSTART.md) ka pehla step chala kar repo clone karein. Phir folder apne coding assistant mein kholein. Agar assistant rules khud na parhe to usay AGENTS.md parhne ka kahein. Private video chat mein upload na karein.

```bash
python3 scripts/setup.py --speech
source .venv/bin/activate
studio doctor
studio client create Studio
studio project create Interview --client Studio
```

Pehli dafa internet chahiye. Speech model taqreeban 78 MB hai. Har naye terminal mein project folder khol kar `source .venv/bin/activate` chalayein. Agar memory kam ho to ghair zaroori apps band kar ke dobara koshish karein.

`Clients/Studio/Projects/Interview/` mein apni video ki copy Raw mein rakhein. Misaal ki videos References mein aur logo, fonts, tasveerein aur ijazat wala music Assets mein rakhein. Asal file mehfooz rakhein.

Assistant ko yeh likhein.

> Studio ka Interview kholo. Reference se sirf raftaar samjho. Baat ka matlab na badalna. Pehle seedha cut dikhao aur jahan alfaaz samajh na aayein wahan mujhe batao.

Preview mein shuru, darmiyan aur aakhir dekhein. Puri video awaaz ke saath sunein. Ghalti ka waqt batayein, jaise “00:04 par naam theek karo aur music thora halka karo. Baqi cut wohi rakho.”

```bash
studio director --client Studio --project Interview status
studio director --client Studio --project Interview resume --quality draft
```

Resume mein pehle wali quality aur framing rakhein. Jab cut pasand aa jaye to kahein “Isi revision ki teen files high quality mein banao, verify karo aur folder dikhao.” `Delivery/v001/` mein Voice.wav sirf saaf awaaz, Simple-Cuts.mp4 seedha cut aur Final-Edit.mp4 mukammal mix hai. Doosra export nayi version mein aata hai.

```bash
studio director --client Studio --project Interview verify-delivery v001
studio director --client Studio --project Interview cleanup --days 30
```

Cleanup pehle sirf list dikhata hai. Is ka asar poore workspace par hota hai. Backup ke baghair .state ya .cache na mitayein. Client ko bhejne se pehle khud tasdeeq karein. [Mazeed jumlay](prompts.md)
