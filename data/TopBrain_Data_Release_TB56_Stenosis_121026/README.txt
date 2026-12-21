##################################################
TopBrain Challenge Data Release

Websites:
https://topbrain2025.grand-challenge.org
https://topbrain2026.grand-challenge.org

  _____           ____            _
 |_   _|__  _ __ | __ ) _ __ __ _(_)_ __
   | |/ _ \| '_ \|  _ \| '__/ _` | | '_ \
   | | (_) | |_) | |_) | | | (_| | | | | |
   |_|\___/| .__/|____/|_|  \__,_|_|_| |_|
           |_|
##################################################


1. Overview

The TopBrain Segmentation Challenge for Whole Brain Vessel Anatomy introduces a dataset with voxel-level annotations of 56 landmark brain vessel anatomies and stenosis annotations for 24 vessels of interest, encompassing both arteries and veins across magnetic resonance angiography (MRA) and computed tomography angiography (CTA) modalities.
The vessel annotation protocol proposed by TopBrain aims to unify and standardize brain vessel anatomy segmentation that can handle real-world anatomical variations.
The stenosis and occlusion labels mark the location, vessel class, and severity for each stenosis site.
The segmentation model developed will have important research and clinical applications for all major vessels of the brain.
The stenosis data can positively impact diagnosis of vascular diseases.


2. Data Usage License

Following the definitions of "https://opendata.swiss/en/terms-of-use" on open data use,
the following license is chosen:
    "Terms of data use:

    Open use. Must provide the source. Use for commercial purposes requires permission of the data owner.
      * You may use this dataset for non-commercial purposes.
      * You may use this dataset for commercial purposes, but you must seek prior permission from the data owner.
      * You must provide the source (author, title and link to the dataset)."

By downloading the data, you agree with the license terms.

For more information, please refer to the "License.txt" file in the same release folder.


3. Contents of Data

The training data consist of
- 50 (=25 pairs) CTA and MRA from the TopCoW image data as the batch-1 and batch-2 releases in 2025
- Voxel annotations for 56 classes of landmark brain vessel anatomies, including the Circle of Willis (CoW) labels from the TopCoW labels
- Stenosis and occlusion annotations for 24 vessels of interest with location, vessel class, and stenosis grade

The training (Tr) data folder has the following sub-folders:

* `imagesTr_topbrain`: Angiographic scans in NIfTI format, 16-bit signed. LPS+ orientation
  * The NIfTI filenames are saved with schema: `topcow_{modality}_{pat_id}_0000.nii.gz`
    * `modality`: `mr` for MRA, `ct` for CTA
    * `pat_id`: Patient ID, `001`, `002`, ...
* `labelsTr_TB56`: Multiclass segmentation masks with 56 TopBrain vessel anatomy labels (TB56)
  * Labels 1-12 and 15 are retained from TopCoW annotations
  * Labels 1-36 are arteries used in the TopAneu challenge vessel masks (TA36) and apply to both modalities
  * Labels 37-48 are veins/sinuses and do not apply to MRA modality
  * Labels 49-56 are external carotid vessels and do not apply to CTA modality
* `labelmap`: Label-map json files with values for each vessel anatomy class and an ITK-SNAP label-definitions file
* `stenosis`: Stenosis and occlusion annotations for each image in json format
  * 24 vessels of interest: BA, ICA-C1-C5, ICA-C6-C7, M1, M2, P1P2, A1A2, VA, OA, VoG, StS, SSS, TS, and SigS
  * Two lists per image: a `stenoses` list and a `missing` list
  * List `stenoses` documents for each stenosis site the following attributes:
    * `location`: `[x, y, z]`, 0-indexed voxel indices along LPS+ axes
    * `vessel`: Vessel class label
    * `d_normal`: Normal diameter (`Dn`) in millimeters to compute stenosis grade
    * `d_stenosis`: Stenosis diameter (`Ds`) in millimeters to compute stenosis grade
    * `grade`: `moderate` (>=50%, <70%), `severe` (>=70%, <100%), or `occlusion`
      * Formula: `(Dn-Ds)/Dn`
  * List `missing` contains the vessel classes from the 24 vessels of interest not present in the image


4. Citation

If you use the TopBrain challenge data in your work, please cite the TopBrain preprint and the TopCoW challenge paper:

* Yang K, Shi P, Huang H, Musio F, Baazaoui H, Aydin OU, Hilbert A, Hamadache RE, Yalcin C, Zhang M, Falcetta D. TopBrain segmentation challenge for whole brain vessel anatomy. medRxiv. 2026 May 30:2026-05.
* Yang K, Musio F, Ma Y, Juchler N, Paetzold JC, Al-Maskari R, Höher L, Li HB, Hamamci IE, Sekuboyina A, Shit S. The TopCoW Challenge—Topology-Aware Circle of Willis Segmentation for CT and MR Angiography. NEJM AI. 2026 Jul 23;3(8):AIdbp2500994.


5. Contact

Kaiyuan Yang (kaiyuan.yang@uzh.ch) from University of Zurich
Pengcheng Shi (shipc1220@gmail.com) from Medical Image Insights

---
Updated Dec-09-2026
