"""
Feature extraction for AI-generated code detection
Focuses on language-agnostic features for cross-language and cross-domain generalization
"""

import re
import numpy as np
from collections import Counter
import string

class CodeFeatureExtractor:
    """Extract language-agnostic features from code snippets"""
    
    def __init__(self):
        self.feature_names = []
    
    def extract_features(self, code_text):
        """Extract all features from a code snippet"""
        features = {}
        
        # Basic statistics
        features.update(self._basic_stats(code_text))
        
        # Structural features
        features.update(self._structural_features(code_text))
        
        # Stylistic features
        features.update(self._stylistic_features(code_text))
        
        # Consistency features
        features.update(self._consistency_features(code_text))
        
        # Comment features
        features.update(self._comment_features(code_text))
        
        # Token-based features
        features.update(self._token_features(code_text))
        
        # Naming convention features
        features.update(self._naming_features(code_text))
        
        return features
    
    def _basic_stats(self, code):
        """Basic code statistics"""
        lines = code.split('\n')
        non_empty_lines = [l for l in lines if l.strip()]
        
        return {
            'total_lines': len(lines),
            'non_empty_lines': len(non_empty_lines),
            'total_chars': len(code),
            'avg_line_length': np.mean([len(l) for l in non_empty_lines]) if non_empty_lines else 0,
            'max_line_length': max([len(l) for l in lines]) if lines else 0,
            'std_line_length': np.std([len(l) for l in non_empty_lines]) if len(non_empty_lines) > 1 else 0,
        }
    
    def _structural_features(self, code):
        """Structural complexity features"""
        # Count various structural elements
        features = {
            'num_braces': code.count('{') + code.count('}'),
            'num_brackets': code.count('[') + code.count(']'),
            'num_parens': code.count('(') + code.count(')'),
            'num_semicolons': code.count(';'),
            'num_commas': code.count(','),
            'nesting_depth': self._estimate_max_nesting(code),
        }
        
        # Control flow keywords (language agnostic)
        control_keywords = ['if', 'else', 'for', 'while', 'switch', 'case', 
                           'try', 'catch', 'finally', 'throw', 'return']
        for keyword in control_keywords:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + keyword + r'\b'
            features[f'count_{keyword}'] = len(re.findall(pattern, code, re.IGNORECASE))
        
        return features
    
    def _estimate_max_nesting(self, code):
        """Estimate maximum nesting depth from brackets"""
        depth = 0
        max_depth = 0
        for char in code:
            if char in '{[(':
                depth += 1
                max_depth = max(max_depth, depth)
            elif char in '}])':
                depth = max(0, depth - 1)
        return max_depth
    
    def _stylistic_features(self, code):
        """Code style and formatting features"""
        lines = code.split('\n')
        non_empty_lines = [l for l in lines if l.strip()]
        
        # Indentation analysis
        indents = []
        for line in non_empty_lines:
            if line:
                indent = len(line) - len(line.lstrip())
                indents.append(indent)
        
        # Whitespace analysis
        spaces = code.count(' ')
        tabs = code.count('\t')
        
        features = {
            'avg_indent': np.mean(indents) if indents else 0,
            'std_indent': np.std(indents) if len(indents) > 1 else 0,
            'max_indent': max(indents) if indents else 0,
            'indent_consistency': np.std(indents) if len(indents) > 1 else 0,
            'spaces_count': spaces,
            'tabs_count': tabs,
            'space_tab_ratio': spaces / (tabs + 1),  # Avoid division by zero
            'whitespace_ratio': (spaces + tabs) / (len(code) + 1),
        }
        
        # Empty line patterns
        empty_lines = [i for i, l in enumerate(lines) if not l.strip()]
        features['empty_line_ratio'] = len(empty_lines) / (len(lines) + 1)
        
        return features
    
    def _consistency_features(self, code):
        """Measure consistency in coding style"""
        # Check for multiple formatting styles
        has_camelCase = bool(re.search(r'[a-z][A-Z]', code))
        has_snake_case = bool(re.search(r'[a-z]_[a-z]', code))
        has_PascalCase = bool(re.search(r'\b[A-Z][a-z]+[A-Z]', code))
        
        features = {
            'has_camelCase': int(has_camelCase),
            'has_snake_case': int(has_snake_case),
            'has_PascalCase': int(has_PascalCase),
            'mixed_naming_styles': int(has_camelCase) + int(has_snake_case) + int(has_PascalCase),
        }
        
        # Operator spacing consistency
        # Check spaces around operators
        spaced_operators = len(re.findall(r'\s[+\-*/=<>]+\s', code))
        unspaced_operators = len(re.findall(r'\S[+\-*/=<>]+\S', code))
        total_ops = spaced_operators + unspaced_operators
        features['operator_spacing_consistency'] = abs(spaced_operators - unspaced_operators) / (total_ops + 1)
        
        return features
    
    def _comment_features(self, code):
        """Features related to comments"""
        # Single-line comments (// or #)
        single_comments = len(re.findall(r'(//|#).*$', code, re.MULTILINE))
        
        # Multi-line comments (/* */ or ''' ''' or """ """)
        multi_comments = len(re.findall(r'/\*.*?\*/', code, re.DOTALL))
        multi_comments += len(re.findall(r'""".*?"""', code, re.DOTALL))
        multi_comments += len(re.findall(r"'''.*?'''", code, re.DOTALL))
        
        # Docstring-like patterns
        docstrings = len(re.findall(r'^\s*("""|\'\'\')', code, re.MULTILINE))
        
        total_lines = len(code.split('\n'))
        
        features = {
            'num_single_comments': single_comments,
            'num_multi_comments': multi_comments,
            'num_docstrings': docstrings,
            'comment_ratio': (single_comments + multi_comments) / (total_lines + 1),
            'has_docstring': int(docstrings > 0),
        }
        
        # Comment length analysis
        comment_texts = re.findall(r'(?://|#)(.*)$', code, re.MULTILINE)
        if comment_texts:
            features['avg_comment_length'] = np.mean([len(c.strip()) for c in comment_texts])
        else:
            features['avg_comment_length'] = 0
        
        return features
    
    def _token_features(self, code):
        """Token-based features"""
        # Extract tokens (words)
        tokens = re.findall(r'\b\w+\b', code)
        
        if not tokens:
            return {
                'num_unique_tokens': 0,
                'token_diversity': 0,
                'avg_token_length': 0,
                'num_short_tokens': 0,
                'num_long_tokens': 0,
            }
        
        token_counts = Counter(tokens)
        
        features = {
            'num_tokens': len(tokens),
            'num_unique_tokens': len(token_counts),
            'token_diversity': len(token_counts) / len(tokens),
            'avg_token_length': np.mean([len(t) for t in tokens]),
            'max_token_length': max([len(t) for t in tokens]),
            'num_short_tokens': sum(1 for t in tokens if len(t) <= 2),
            'num_long_tokens': sum(1 for t in tokens if len(t) >= 15),
        }
        
        # Most common tokens (excluding very common keywords)
        common_keywords = {'if', 'for', 'while', 'return', 'int', 'void', 'class', 'def'}
        filtered_tokens = [t for t in tokens if t.lower() not in common_keywords]
        if filtered_tokens:
            most_common = Counter(filtered_tokens).most_common(1)[0][1]
            features['max_token_frequency'] = most_common / len(filtered_tokens)
        else:
            features['max_token_frequency'] = 0
        
        return features
    
    def _naming_features(self, code):
        """Features related to identifier naming"""
        # Extract identifiers (variable/function names)
        # This is a heuristic approach
        identifiers = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', code)
        
        # Filter out common keywords
        keywords = {
            'if', 'else', 'for', 'while', 'return', 'int', 'float', 'double', 'char',
            'void', 'class', 'def', 'import', 'from', 'include', 'public', 'private',
            'static', 'const', 'let', 'var', 'function', 'true', 'false', 'null',
            'none', 'self', 'this', 'new', 'try', 'catch', 'finally', 'throw'
        }
        identifiers = [i for i in identifiers if i.lower() not in keywords]
        
        if not identifiers:
            return {
                'avg_identifier_length': 0,
                'num_single_char_vars': 0,
                'num_very_long_identifiers': 0,
                'identifier_length_std': 0,
            }
        
        features = {
            'avg_identifier_length': np.mean([len(i) for i in identifiers]),
            'num_single_char_vars': sum(1 for i in identifiers if len(i) == 1),
            'num_very_long_identifiers': sum(1 for i in identifiers if len(i) > 20),
            'identifier_length_std': np.std([len(i) for i in identifiers]),
        }
        
        # Check for descriptive vs cryptic naming
        vowels = set('aeiouAEIOU')
        descriptive = sum(1 for i in identifiers if len(i) > 3 and any(v in i for v in vowels))
        features['descriptive_names_ratio'] = descriptive / len(identifiers)
        
        return features
    
    def extract_batch(self, code_list):
        """Extract features for a batch of code snippets"""
        feature_dicts = [self.extract_features(code) for code in code_list]
        
        # Get all feature names
        if not self.feature_names:
            self.feature_names = list(feature_dicts[0].keys())
        
        # Convert to numpy array
        feature_matrix = np.array([[d.get(name, 0) for name in self.feature_names] 
                                   for d in feature_dicts])
        
        return feature_matrix, self.feature_names


def test_extractor():
    """Test the feature extractor"""
    # Sample AI-generated looking code
    ai_code = """
def calculate_sum(numbers):
    \"\"\"
    Calculate the sum of numbers in a list.
    
    Args:
        numbers: A list of numbers
        
    Returns:
        The sum of all numbers
    \"\"\"
    total = 0
    for number in numbers:
        total = total + number
    return total
"""
    
    # Sample human-written looking code
    human_code = """
def calc_sum(nums):
    # quick sum
    s=0
    for n in nums:
        s+=n
    return s
"""
    
    extractor = CodeFeatureExtractor()
    
    print("AI-like code features:")
    ai_features = extractor.extract_features(ai_code)
    for k, v in list(ai_features.items())[:10]:
        print(f"  {k}: {v:.3f}")
    
    print("\nHuman-like code features:")
    human_features = extractor.extract_features(human_code)
    for k, v in list(human_features.items())[:10]:
        print(f"  {k}: {v:.3f}")
    
    print(f"\nTotal features extracted: {len(ai_features)}")


if __name__ == "__main__":
    test_extractor()