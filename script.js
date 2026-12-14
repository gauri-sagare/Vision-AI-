document.addEventListener('DOMContentLoaded', () => {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');

    // UI Containers
    const uploadContainer = document.getElementById('uploadContainer');
    const processingContainer = document.getElementById('processingContainer');
    const progressText = document.getElementById('progressText');
    const previewVideo = document.getElementById('previewVideo');

    if (uploadArea && fileInput) {
        uploadArea.addEventListener('click', () => {
            fileInput.click();
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                uploadAndAnalyze(e.target.files[0]);
            }
        });

        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.style.borderColor = 'var(--primary)';
            uploadArea.style.background = 'rgba(99, 102, 241, 0.1)';
        });

        uploadArea.addEventListener('dragleave', (e) => {
            e.preventDefault();
            uploadArea.style.borderColor = 'var(--glass-border)';
            uploadArea.style.background = 'rgba(0,0,0,0.2)';
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.style.borderColor = 'var(--glass-border)';
            uploadArea.style.background = 'rgba(0,0,0,0.2)';
            if (e.dataTransfer.files.length > 0) {
                uploadAndAnalyze(e.dataTransfer.files[0]);
            }
        });
    }

    async function uploadAndAnalyze(file) {
        // Change UI to Processing State with Video Playback
        uploadContainer.style.display = 'none';

        // Setup Video Preview
        const url = URL.createObjectURL(file);
        previewVideo.src = url;

        // Show processing container
        processingContainer.style.display = 'block';

        const formData = new FormData();
        formData.append('video', file);

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                uploadContainer.style.display = 'block';
                processingContainer.style.display = 'none';
                alert(data.error || 'There was an error analyzing the video.');
                return;
            }

            // If success, Backend returns a redirect URL to the Conclusion page
            if (data.status === "success" && data.redirect) {
                progressText.innerText = "Analysis Complete! Redirecting...";
                setTimeout(() => {
                    window.location.href = data.redirect;
                }, 800);
            }

        } catch (err) {
            uploadContainer.style.display = 'block';
            processingContainer.style.display = 'none';
            alert('Network error while analyzing video. ' + err.message);
        }
    }

    // Profile Page Initialization
    const totalVideosE = document.getElementById('totalVideos');
    const safeActE = document.getElementById('safeActivities');
    const unsafeActE = document.getElementById('unsafeActivities');
    const userDataE = document.getElementById('userData');

    if (totalVideosE && safeActE && unsafeActE) {
        let userEmail = 'anonymous';
        if (userDataE && userDataE.dataset.email) {
            userEmail = userDataE.dataset.email;
        }
        const storageKey = `activityStats_${userEmail}`;
        const stats = JSON.parse(localStorage.getItem(storageKey)) || { total: 0, safe: 0, unsafe: 0 };

        totalVideosE.textContent = stats.total;
        safeActE.textContent = stats.safe;
        unsafeActE.textContent = stats.unsafe;
    }
});
