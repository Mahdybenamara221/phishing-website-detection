# Phishing Website Detection with Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mahdybenamara221/phishing-website-detection/blob/main/phishing_detection.ipynb)

**Authors:** Mahdi Ben Amara & Iyed Ben Aissa

Project 2 of *Deep Learning Projects for Cybersecurity*: classify websites as phishing or legitimate from 30 URL, domain and page properties ([UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites)), and find which properties matter most.

| File | Content |
|------|---------|
| `phishing_detection.ipynb` | Full notebook (PyTorch MLP + baselines), with outputs. Downloads the data itself. |
| `report/Technical_Report_Phishing_Detection.pdf` | 2-page technical report (also as `.docx`) |

**Result:** the MLP reaches 94.9 % accuracy and 0.992 ROC-AUC on a leak-free test set (95.2 ± 0.8 % over 5 splits). 47 % of the raw rows are duplicates; a naive random split would report 97.2 %.

Run locally: `pip install -r requirements.txt`, then open the notebook.
