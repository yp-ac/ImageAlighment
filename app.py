import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(layout="wide", page_title="Image Alignment App")

st.title("Image Alignment App")
st.markdown("---")  # Add a separator line

st.sidebar.header("Upload Images")
form_file = st.sidebar.file_uploader("Upload Form Image", type=["jpg", "jpeg", "png"])
scanned_file = st.sidebar.file_uploader("Upload Scanned Form Image", type=["jpg", "jpeg", "png"])

st.sidebar.header("Alignment Parameters")
max_features = st.sidebar.slider("Max ORB Features", 100, 1000, 500, 50)
match_percent = st.sidebar.slider("Top Match Percentage", 0.05, 0.5, 0.1, 0.05)

st.sidebar.header("Preprocessing")
denoise = st.sidebar.checkbox("Denoise", value=False)

if form_file and scanned_file:
    # Read images
    form_image = Image.open(form_file)
    scanned_image = Image.open(scanned_file)

    # Convert to numpy arrays
    im1 = np.array(form_image)
    im2 = np.array(scanned_image)

    # Convert to RGB if necessary
    if im1.shape[2] == 4:  # RGBA
        im1 = cv2.cvtColor(im1, cv2.COLOR_RGBA2RGB)
    elif im1.shape[2] == 3:  # BGR to RGB
        im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2RGB)

    if im2.shape[2] == 4:  # RGBA
        im2 = cv2.cvtColor(im2, cv2.COLOR_RGBA2RGB)
    elif im2.shape[2] == 3:  # BGR to RGB
        im2 = cv2.cvtColor(im2, cv2.COLOR_BGR2RGB)

    # Apply preprocessing
    if denoise:
        im1 = cv2.fastNlMeansDenoisingColored(im1, None, 10, 10, 7, 21)
        im2 = cv2.fastNlMeansDenoisingColored(im2, None, 10, 10, 7, 21)

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Original Images", "Keypoints", "Matches", "Aligned Result"])

    with tab1:
        st.header("Original Images")
        col1, col2, col3 = st.columns([0.5, 8, 0.5])
        with col2:
            col_a, col_b = st.columns(2)
            with col_a:
                st.image(im1, caption="Form Image", width='stretch')
            with col_b:
                st.image(im2, caption="Scanned Form Image", width='stretch')

    with tab2:
        st.header("Keypoints Detection")
        # Find keypoints
        im1_gray = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY)
        im2_gray = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY)

        MAX_NUM_FEATURES = max_features
        orb = cv2.ORB_create(MAX_NUM_FEATURES)
        keypoints1, descriptors1 = orb.detectAndCompute(im1_gray, None)
        keypoints2, descriptors2 = orb.detectAndCompute(im2_gray, None)

        # Display keypoints
        im1_display = cv2.drawKeypoints(im1, keypoints1, outImage=np.array([]), color=(0, 128, 128), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        im2_display = cv2.drawKeypoints(im2, keypoints2, outImage=np.array([]), color=(0, 128, 128), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        col1, col2, col3 = st.columns([0.5, 8, 0.5])
        with col2:
            col_a, col_b = st.columns(2)
            with col_a:
                st.image(im1_display, caption=f"Form Image Keypoints ({len(keypoints1)})", width='stretch')
            with col_b:
                st.image(im2_display, caption=f"Scanned Form Image Keypoints ({len(keypoints2)})", width='stretch')

    with tab3:
        st.header("Keypoint Matches")
        # Match keypoints
        matcher = cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)
        matches = list(matcher.match(descriptors1, descriptors2, None))
        matches.sort(key=lambda x: x.distance, reverse=False)

        numGoodMatches = int(len(matches) * match_percent)  # limit to top percentage of matches
        matches = matches[:numGoodMatches]

        # Display matches
        im_matches = cv2.drawMatches(im1, keypoints1, im2, keypoints2, matches, None)
        col1, col2, col3 = st.columns([0.5, 8, 0.5])
        with col2:
            st.image(im_matches, caption=f"Top {len(matches)} Keypoint Matches", width='stretch')

    with tab4:
        st.header("Aligned Result")
        # Find homography
        points1 = np.zeros((len(matches), 2), dtype=np.float32)
        points2 = np.zeros((len(matches), 2), dtype=np.float32)

        for i, match in enumerate(matches):
            points1[i, :] = keypoints1[match.queryIdx].pt
            points2[i, :] = keypoints2[match.trainIdx].pt

        h, mask = cv2.findHomography(points2, points1, cv2.RANSAC)

        # Warp image
        height, width, channels = im1.shape
        im2_reg = cv2.warpPerspective(im2, h, (width, height))

        # Metrics
        inliers = np.sum(mask)  # Number of inliers from RANSAC
        col1, col2, col3 = st.columns([0.5, 8, 0.5])
        with col2:
            col_metrics = st.columns(2)
            with col_metrics[0]:
                st.metric("Inliers (Good Matches)", inliers)
            with col_metrics[1]:
                st.metric("Total Matches Used", len(matches))

            col_a, col_b = st.columns(2)
            with col_a:
                st.image(im1, caption="Original Form", width='stretch')
            with col_b:
                st.image(im2_reg, caption="Aligned Scanned Form", width='stretch')

            # Download button
            im2_reg_pil = Image.fromarray(im2_reg)
            buf = io.BytesIO()
            im2_reg_pil.save(buf, format="PNG")
            byte_im = buf.getvalue()
            
            st.download_button(
                label="Download Aligned Image",
                data=byte_im,
                file_name="aligned_form.png",
                mime="image/png",
                key="download_aligned"
            )

else:
    st.info("Please upload both images to proceed.")