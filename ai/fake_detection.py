import logging
import os
from typing import Tuple, Optional, List, Dict
from math import radians, sin, cos, asin, sqrt
from PIL import Image, ExifTags
from PIL.ExifTags import TAGS

logger = logging.getLogger(__name__)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees) in kilometers.
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon/2) ** 2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    return c * r


class FakeReportDetector:
    """
    Duplicate/fake detector using TF-IDF similarity + location proximity.
    
    Uses multiple signals to detect potentially fake or duplicate reports:
    1. Text similarity using TF-IDF vectorization
    2. Location proximity (reports within 100m of each other)
    3. Temporal patterns (multiple reports in short time)
    4. Basic content validation
    
    If scikit-learn is unavailable, falls back to heuristic methods.
    """
    
    def __init__(self):
        self.vectorizer = None
        self.min_text_length = 10
        self.proximity_threshold_km = 0.1  # 100 meters
        self.similarity_threshold = 0.7
        self.temporal_window_minutes = 30
        self._ensure_vectorizer()
    
    def _ensure_vectorizer(self):
        """Initialize TF-IDF vectorizer if scikit-learn is available."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(
                min_df=1,
                max_features=5000,
                stop_words='english',
                ngram_range=(1, 2),  # Include bigrams
                lowercase=True,
                strip_accents='unicode'
            )
            logger.info("TF-IDF vectorizer initialized successfully")
        except ImportError:
            logger.warning("scikit-learn not available, using heuristic similarity")
            self.vectorizer = None
        except Exception as e:
            logger.error(f"Failed to initialize TF-IDF vectorizer: {e}")
            self.vectorizer = None
    
    def _calculate_text_similarity(self, text: str, corpus: List[str]) -> float:
        """
        Calculate text similarity using TF-IDF cosine similarity.
        
        Args:
            text: Input text to compare
            corpus: List of existing texts to compare against
            
        Returns:
            Maximum similarity score (0-1)
        """
        if not self.vectorizer or not corpus or not text:
            return 0.0
        
        try:
            import numpy as np
            
            # Prepare documents (input text + corpus)
            documents = [text] + corpus
            
            # Fit and transform
            tfidf_matrix = self.vectorizer.fit_transform(documents)
            
            if tfidf_matrix.shape[0] < 2:
                return 0.0
            
            # Calculate cosine similarity
            input_vector = tfidf_matrix[0].toarray()[0]
            corpus_vectors = tfidf_matrix[1:].toarray()
            
            if corpus_vectors.size == 0:
                return 0.0
            
            # Compute cosine similarities
            similarities = []
            for corpus_vector in corpus_vectors:
                # Cosine similarity formula
                dot_product = np.dot(input_vector, corpus_vector)
                norm_input = np.linalg.norm(input_vector)
                norm_corpus = np.linalg.norm(corpus_vector)
                
                if norm_input == 0 or norm_corpus == 0:
                    similarities.append(0.0)
                else:
                    similarity = dot_product / (norm_input * norm_corpus)
                    similarities.append(similarity)
            
            max_similarity = float(np.max(similarities)) if similarities else 0.0
            logger.debug(f"Text similarity calculated: {max_similarity:.3f}")
            return max_similarity
            
        except Exception as e:
            logger.error(f"Error calculating text similarity: {e}")
            return self._heuristic_text_similarity(text, corpus)
    
    def _heuristic_text_similarity(self, text: str, corpus: List[str]) -> float:
        """
        Fallback heuristic text similarity using simple word overlap.
        
        Args:
            text: Input text
            corpus: List of texts to compare against
            
        Returns:
            Similarity score (0-1)
        """
        if not text or not corpus:
            return 0.0
        
        text_words = set(text.lower().split())
        if not text_words:
            return 0.0
        
        max_similarity = 0.0
        
        for corpus_text in corpus:
            if not corpus_text:
                continue
                
            corpus_words = set(corpus_text.lower().split())
            if not corpus_words:
                continue
            
            # Jaccard similarity
            intersection = text_words.intersection(corpus_words)
            union = text_words.union(corpus_words)
            
            if union:
                similarity = len(intersection) / len(union)
                max_similarity = max(max_similarity, similarity)
        
        return max_similarity
    
    def _check_location_proximity(self, 
                                latitude: Optional[str], 
                                longitude: Optional[str],
                                recent_reports: List[Dict]) -> bool:
        """
        Check if the report location is too close to recent reports.
        
        Args:
            latitude: Input latitude as string
            longitude: Input longitude as string
            recent_reports: List of recent report dictionaries
            
        Returns:
            True if location is suspiciously close to recent reports
        """
        try:
            if latitude is None or longitude is None:
                return False
            
            input_lat = float(latitude)
            input_lng = float(longitude)
            
            # Check bounds
            if not (-90.0 <= input_lat <= 90.0 and -180.0 <= input_lng <= 180.0):
                logger.warning(f"Invalid coordinates: {input_lat}, {input_lng}")
                return True  # Invalid coordinates are suspicious
            
            for report in recent_reports:
                location = report.get("location") or {}
                report_lat = location.get("latitude")
                report_lng = location.get("longitude")
                
                if report_lat is None or report_lng is None:
                    continue
                
                try:
                    distance = _haversine_km(input_lat, input_lng, report_lat, report_lng)
                    
                    if distance <= self.proximity_threshold_km:
                        logger.debug(f"Found nearby report within {distance*1000:.0f}m")
                        return True
                        
                except (ValueError, TypeError) as e:
                    logger.warning(f"Error calculating distance: {e}")
                    continue
            
            return False
            
        except (ValueError, TypeError) as e:
            logger.warning(f"Error processing location: {e}")
            return True  # Treat parsing errors as suspicious
    
    def _check_temporal_patterns(self, recent_reports: List[Dict]) -> float:
        """
        Check for suspicious temporal patterns in recent reports.
        
        Args:
            recent_reports: List of recent reports
            
        Returns:
            Suspicion score (0-1)
        """
        try:
            from datetime import datetime, timedelta
            
            if not recent_reports:
                return 0.0
            
            current_time = datetime.utcnow()
            recent_count = 0
            
            for report in recent_reports:
                try:
                    created_at = report.get("created_at", "")
                    if not created_at:
                        continue
                    
                    # Parse ISO format timestamp
                    report_time = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                    time_diff = current_time - report_time
                    
                    if time_diff <= timedelta(minutes=self.temporal_window_minutes):
                        recent_count += 1
                        
                except (ValueError, TypeError) as e:
                    logger.debug(f"Error parsing timestamp: {e}")
                    continue
            
            # Calculate suspicion based on frequency
            if recent_count >= 5:  # 5+ reports in 30 minutes is suspicious
                return 0.8
            elif recent_count >= 3:  # 3+ reports is moderately suspicious
                return 0.5
            elif recent_count >= 2:  # 2+ reports is slightly suspicious
                return 0.3
            
            return 0.0
            
        except ImportError:
            logger.warning("datetime module unavailable")
            return 0.0
        except Exception as e:
            logger.error(f"Error checking temporal patterns: {e}")
            return 0.0
    
    def _check_ai_generated_image(self, image_path: Optional[str]) -> Tuple[bool, float]:
        """
        Check if image is AI-generated using metadata and visual analysis.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (is_ai_generated, confidence_score)
        """
        if not image_path or not os.path.exists(image_path):
            return False, 0.0
        
        try:
            with Image.open(image_path) as img:
                # Check EXIF data for AI generation indicators
                exif_score = self._analyze_exif_for_ai(img)
                
                # Check file properties (filename, size, etc.)
                file_score = self._analyze_file_properties(image_path)
                
                # Check image characteristics
                visual_score = self._analyze_visual_characteristics(img)
                
                # Combine scores with adjusted weights
                total_score = (exif_score * 0.3) + (file_score * 0.6) + (visual_score * 0.1)
                is_ai = total_score > 0.5  # Lower threshold for better detection
                
                if is_ai:
                    logger.warning(f"AI-generated image detected: {os.path.basename(image_path)} (score: {total_score:.3f})")
                else:
                    logger.debug(f"Image appears genuine: {os.path.basename(image_path)} (score: {total_score:.3f})")
                
                return is_ai, total_score
                
        except Exception as e:
            logger.error(f"Error analyzing image for AI generation: {e}")
            return False, 0.0
    
    def _analyze_exif_for_ai(self, img: Image.Image) -> float:
        """Analyze EXIF data for AI generation indicators"""
        try:
            exif = img._getexif()
            if not exif:
                return 0.3  # Missing EXIF is suspicious for real photos
            
            score = 0.0
            
            # Convert EXIF to readable format
            exif_dict = {TAGS.get(tag, tag): value for tag, value in exif.items()}
            
            # Check for AI generation indicators in software/creator fields
            ai_indicators = [
                'midjourney', 'dall-e', 'dalle', 'stable diffusion', 'stablediffusion',
                'gpt', 'ai', 'artificial', 'generated', 'synthetic', 'deepfake',
                'gan', 'neural', 'machine learning', 'ml', 'adobe firefly',
                'canva', 'runway', 'leonardo', 'playground'
            ]
            
            # Check software field
            software = str(exif_dict.get('Software', '')).lower()
            if any(indicator in software for indicator in ai_indicators):
                score += 0.8
            
            # Check artist/creator field
            artist = str(exif_dict.get('Artist', '')).lower()
            if any(indicator in artist for indicator in ai_indicators):
                score += 0.7
            
            # Check description/comment fields
            description = str(exif_dict.get('ImageDescription', '')).lower()
            if any(indicator in description for indicator in ai_indicators):
                score += 0.6
            
            # Check for missing camera info (real photos usually have this)
            camera_fields = ['Make', 'Model', 'DateTime', 'ExposureTime', 'FNumber']
            missing_camera_info = sum(1 for field in camera_fields if field not in exif_dict)
            if missing_camera_info >= 4:
                score += 0.4
            
            # Check for perfect/unrealistic camera settings
            if 'ExposureTime' in exif_dict:
                exposure = exif_dict['ExposureTime']
                if isinstance(exposure, tuple) and exposure[1] == 1:  # Perfect 1 second exposure
                    score += 0.2
            
            return min(score, 1.0)
            
        except Exception as e:
            logger.debug(f"EXIF analysis error: {e}")
            return 0.3  # Default suspicion for EXIF errors
    
    def _analyze_file_properties(self, image_path: str) -> float:
        """Analyze file properties for AI generation indicators"""
        try:
            score = 0.0
            
            # Check filename for AI indicators
            filename = os.path.basename(image_path).lower()
            ai_filename_patterns = [
                'generated', 'ai_', 'dalle', 'midjourney', 'stable_diffusion',
                'synthetic', 'fake', 'artificial', 'gan_', 'neural_',
                'gemini', 'chatgpt', 'gpt', 'openai', 'claude', 'bard'
            ]
            
            if any(pattern in filename for pattern in ai_filename_patterns):
                score += 0.8  # Higher score for obvious AI indicators
                logger.info(f"AI filename pattern detected: {filename}")
            
            # Check for specific AI service patterns
            if 'gemini' in filename:
                score += 0.9  # Very high confidence for Gemini
            elif 'dalle' in filename or 'dall-e' in filename:
                score += 0.9
            elif 'midjourney' in filename:
                score += 0.9
            
            # Check file size patterns (AI images often have specific size ranges)
            file_size = os.path.getsize(image_path)
            
            # Very small files (< 50KB) or very large files (> 10MB) without compression artifacts
            if file_size < 50000:
                score += 0.3
            elif file_size > 10000000:
                score += 0.2
            
            # Check creation time vs modification time
            stat = os.stat(image_path)
            if abs(stat.st_ctime - stat.st_mtime) < 1:  # Created and modified at exact same time
                score += 0.2
            
            return min(score, 1.0)
            
        except Exception as e:
            logger.debug(f"File properties analysis error: {e}")
            return 0.0
    
    def _analyze_visual_characteristics(self, img: Image.Image) -> float:
        """Analyze visual characteristics that may indicate AI generation"""
        try:
            score = 0.0
            
            # Check image dimensions (AI often generates specific sizes)
            width, height = img.size
            
            # Common AI generation sizes
            ai_common_sizes = [
                (512, 512), (1024, 1024), (768, 768), (256, 256),
                (512, 768), (768, 512), (1024, 768), (768, 1024)
            ]
            
            if (width, height) in ai_common_sizes or (height, width) in ai_common_sizes:
                score += 0.4
            
            # Check for perfect square or common AI ratios
            if width == height:  # Perfect square
                score += 0.2
            elif width / height in [1.5, 2/3, 3/2, 4/3, 3/4]:  # Common AI ratios
                score += 0.1
            
            # Check color mode (AI often generates RGB)
            if img.mode == 'RGB' and not hasattr(img, 'transparency'):
                score += 0.1
            
            return min(score, 1.0)
            
        except Exception as e:
            logger.debug(f"Visual characteristics analysis error: {e}")
            return 0.0
    def _validate_content_with_details(self, text: str, image_path: Optional[str], details: Dict) -> Tuple[bool, float]:
        """
        Validate content with detailed feedback for user transparency.
        """
        suspicion_score = 0.0
        
        if not text and not image_path:
            details["content_issues"].append("No text or image provided")
            return False, 0.9
        
        if text:
            if len(text.strip()) < self.min_text_length:
                suspicion_score += 0.3
                details["content_issues"].append("Text too short")
            
            if len(set(text.lower())) < len(text) * 0.3:
                suspicion_score += 0.4
                details["content_issues"].append("Repetitive text pattern")
            
            spam_indicators = ['click here', 'free', 'win now', 'limited time', 'act now']
            spam_count = sum(1 for indicator in spam_indicators if indicator in text.lower())
            if spam_count > 0:
                suspicion_score += 0.5
                details["content_issues"].append("Spam-like content detected")
        
        if image_path:
            try:
                if not os.path.exists(image_path):
                    suspicion_score += 0.3
                    details["content_issues"].append("Image file not found")
                elif os.path.getsize(image_path) < 1024:
                    suspicion_score += 0.4
                    details["content_issues"].append("Image file too small")
                else:
                    is_ai, ai_score = self._check_ai_generated_image(image_path)
                    if is_ai:
                        suspicion_score += ai_score * 0.9
                        details["ai_detection"] = {
                            "detected": True,
                            "score": ai_score,
                            "reasons": self._get_ai_detection_reasons(image_path)
                        }
            except Exception as e:
                suspicion_score += 0.2
                details["content_issues"].append(f"Image validation error: {str(e)}")
        
        return suspicion_score < 0.7, min(suspicion_score, 1.0)
    
    def _get_ai_detection_reasons(self, image_path: str) -> List[str]:
        """Get specific reasons why image was flagged as AI-generated"""
        reasons = []
        filename = os.path.basename(image_path).lower()
        
        # Check filename patterns
        ai_patterns = ['gemini', 'dalle', 'midjourney', 'generated', 'ai_']
        for pattern in ai_patterns:
            if pattern in filename:
                reasons.append(f"Filename contains '{pattern}'")
                break
        
        # Check EXIF (simplified)
        try:
            with Image.open(image_path) as img:
                exif = img._getexif()
                if not exif:
                    reasons.append("Missing camera EXIF data")
                else:
                    exif_dict = {TAGS.get(tag, tag): value for tag, value in exif.items()}
                    software = str(exif_dict.get('Software', '')).lower()
                    if any(ai in software for ai in ['ai', 'generated', 'synthetic']):
                        reasons.append("AI software signature in EXIF")
        except:
            pass
        
        # Check dimensions
        try:
            with Image.open(image_path) as img:
                w, h = img.size
                if w == h and w in [512, 1024, 768]:
                    reasons.append(f"Common AI dimensions ({w}x{h})")
        except:
            pass
        
        return reasons or ["AI patterns detected"]
    
    def is_fake(self,
                text: str,
                image_path: Optional[str],
                latitude: Optional[str],
                longitude: Optional[str],
                recent_reports: Optional[List[Dict]] = None) -> Tuple[bool, float, Dict]:
        """
        Determine if a report is potentially fake or duplicate with detailed feedback.
        
        Args:
            text: Report description text
            image_path: Path to uploaded image
            latitude: Location latitude as string
            longitude: Location longitude as string
            recent_reports: List of recent report dictionaries
            
        Returns:
            Tuple of (is_fake, fake_score, detection_details)
        """
        logger.debug("Starting fake detection analysis")
        
        recent_reports = recent_reports or []
        total_score = 0.0
        weight_sum = 0.0
        detection_details = {
            "ai_detection": {"detected": False, "score": 0.0, "reasons": []},
            "content_issues": [],
            "location_suspicious": False,
            "temporal_suspicious": False,
            "text_similarity": 0.0,
            "final_verdict": "genuine"
        }
        
        # 1. Content validation with AI detection
        content_valid, content_score = self._validate_content_with_details(text, image_path, detection_details)
        if not content_valid:
            logger.warning("Content validation failed")
        
        total_score += content_score * 0.3
        weight_sum += 0.3
        
        # 2. Text similarity check
        if text and recent_reports:
            corpus = []
            for report in recent_reports:
                report_text = report.get("text") or report.get("voice_text") or ""
                if report_text:
                    corpus.append(report_text)
            
            if corpus:
                text_similarity = self._calculate_text_similarity(text, corpus)
                detection_details["text_similarity"] = text_similarity
                total_score += text_similarity * 0.4
                weight_sum += 0.4
                
                if text_similarity > 0.8:
                    logger.warning(f"High text similarity detected: {text_similarity:.3f}")
        
        # 3. Location proximity check
        if latitude is not None and longitude is not None and recent_reports:
            is_near = self._check_location_proximity(latitude, longitude, recent_reports)
            detection_details["location_suspicious"] = is_near
            proximity_score = 0.7 if is_near else 0.0
            total_score += proximity_score * 0.2
            weight_sum += 0.2
        
        # 4. Temporal patterns
        temporal_score = self._check_temporal_patterns(recent_reports)
        detection_details["temporal_suspicious"] = temporal_score > 0.3
        total_score += temporal_score * 0.1
        weight_sum += 0.1
        
        # Normalize score
        if weight_sum > 0:
            final_score = total_score / weight_sum
        else:
            final_score = 0.0
        
        # Determine threshold based on AI detection
        ai_threshold = 0.5 if detection_details["ai_detection"]["detected"] else self.similarity_threshold
        is_fake = final_score >= ai_threshold
        
        detection_details["final_verdict"] = "fake" if is_fake else "genuine"
        
        logger.info(f"Fake detection result: {'FAKE' if is_fake else 'GENUINE'} "
                   f"(score: {final_score:.3f})")
        
        return is_fake, final_score, detection_details
    
    def get_detection_info(self) -> Dict:
        """Get information about the fake detection system."""
        return {
            "vectorizer_available": self.vectorizer is not None,
            "proximity_threshold_m": self.proximity_threshold_km * 1000,
            "similarity_threshold": self.similarity_threshold,
            "temporal_window_minutes": self.temporal_window_minutes,
            "min_text_length": self.min_text_length,
            "ai_image_detection": True,
            "supported_ai_detectors": [
                "EXIF metadata analysis",
                "File properties check", 
                "Visual characteristics",
                "AI software signatures"
            ]
        }
