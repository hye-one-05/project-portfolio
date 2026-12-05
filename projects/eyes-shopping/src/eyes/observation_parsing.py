"""Conservative recovery of independent fields, without inventing observations."""
import json
from pydantic import ValidationError
from .schemas import IngredientMention,ProductObservation

VERSION='conservative-fields-v1'


def parse_observation(text):
    data=json.loads(text);notes=[]
    if not isinstance(data,dict):raise ValueError('Observation must be an object.')
    # One malformed optional component must not invalidate unrelated fields.
    # Invalid entries are discarded, never numerically or semantically guessed.
    if isinstance(data.get('ingredient_mentions'),list):
        valid=[]
        for index,item in enumerate(data['ingredient_mentions']):
            try:valid.append(IngredientMention.model_validate(item).model_dump())
            except ValidationError:
                notes.append({'field':f'ingredient_mentions[{index}]','action':'discard_invalid_optional_entry'})
        data['ingredient_mentions']=valid
    # A contradictory unseen-label claim cannot supply formal declarations.
    if data.get('allergen_label_status') in {'not_visible','unreadable'} and isinstance(data.get('allergen_declarations'),list) and data['allergen_declarations']:
        data['allergen_declarations']=[]
        notes.append({'field':'allergen_declarations','action':'discard_unseen_label_claims'})
    # Follow-up is a conservative server policy, not a fact guessed by the VLM.
    if isinstance(data.get('ingredients'),dict) and isinstance(data.get('sugar'),dict):
        missing=(data.get('allergen_label_status')!='readable' or data['ingredients'].get('status')!='visible' or data['sugar'].get('status')!='visible')
        if missing and data.get('needs_additional_image') is False:
            data['needs_additional_image']=True
            notes.append({'field':'needs_additional_image','action':'request_missing_information'})
    if data.get('needs_additional_image') is True and not data.get('requested_region'):
        data['requested_region']='제품명과 원재료·알레르기 표시, 영양성분표'
        notes.append({'field':'requested_region','action':'request_missing_information'})
    elif data.get('needs_additional_image') is False and data.get('requested_region') is not None:
        data['requested_region']=None
        notes.append({'field':'requested_region','action':'remove_inconsistent_request'})
    # Core field shape, status/value consistency, quantities and extra fields
    # still fail closed. No inferred numbers, ingredients or positive claims.
    return ProductObservation.model_validate(data).model_dump(),notes
