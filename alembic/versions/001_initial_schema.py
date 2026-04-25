"""Initial schema creation.

Revision ID: 001_initial_schema
Revises: 
Create Date: 2026-04-25 12:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '001_initial_schema'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create initial database schema."""
    # Create origins table
    op.create_table(
        'origins',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('country', sa.String(length=100), nullable=False),
        sa.Column('altitude_meters', sa.Integer(), nullable=False),
        sa.Column('altitude_category', sa.String(length=50), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.Index('ix_origins_country', 'country'),
        sa.Index('ix_origins_country_altitude', 'country', 'altitude_meters'),
    )

    # Create ml_models table (independent)
    op.create_table(
        'ml_models',
        sa.Column('id', sa.String(length=100), nullable=False),
        sa.Column('model_type', sa.String(length=50), nullable=False),
        sa.Column('prediction_type', sa.String(length=50), nullable=False),
        sa.Column('version', sa.String(length=20), nullable=False),
        sa.Column('metrics', sa.JSON(), nullable=True),
        sa.Column('input_features', sa.JSON(), nullable=True),
        sa.Column('output_schema', sa.JSON(), nullable=True),
        sa.Column('dependencies', sa.JSON(), nullable=True),
        sa.Column('trained_at', sa.DateTime(), nullable=False),
        sa.Column('file_path', sa.String(length=255), nullable=False),
        sa.Column('is_active', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.Index('ix_ml_models_prediction_type', 'prediction_type'),
        sa.Index('ix_ml_models_is_active', 'is_active'),
        sa.Index('ix_ml_models_created_at', 'created_at'),
    )

    # Create sensory_profiles table (before roasting_batches FK)
    op.create_table(
        'sensory_profiles',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('roasting_batch_id', sa.Integer(), nullable=False),
        sa.Column('aroma', sa.Float(), nullable=False),
        sa.Column('flavor', sa.Float(), nullable=False),
        sa.Column('aftertaste', sa.Float(), nullable=False),
        sa.Column('acidity', sa.Float(), nullable=False),
        sa.Column('body', sa.Float(), nullable=False),
        sa.Column('balance', sa.Float(), nullable=False),
        sa.Column('sweetness', sa.Float(), nullable=False),
        sa.Column('uniformity', sa.Float(), nullable=False),
        sa.Column('clean_cup', sa.Float(), nullable=False),
        sa.Column('cupper_points', sa.Float(), nullable=False),
        sa.Column('total_cup_points', sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('roasting_batch_id'),
        sa.Index('ix_sensory_profiles_total_cup_points', 'total_cup_points'),
    )

    # Create roast_profiles table
    op.create_table(
        'roast_profiles',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('roasting_batch_id', sa.Integer(), nullable=False),
        sa.Column('level', sa.String(length=50), nullable=False),
        sa.Column('charge_temp_c', sa.Float(), nullable=False),
        sa.Column('end_temp_c', sa.Float(), nullable=False),
        sa.Column('total_time_min', sa.Float(), nullable=False),
        sa.Column('development_time_sec', sa.Integer(), nullable=False),
        sa.Column('development_time_ratio_pct', sa.Float(), nullable=False),
        sa.Column('rate_of_rise_c_per_min', sa.Float(), nullable=False),
        sa.Column('airflow_pct', sa.Integer(), nullable=False),
        sa.Column('drum_speed_rpm', sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('roasting_batch_id'),
        sa.Index('ix_roast_profiles_level', 'level'),
    )

    # Create harvests table
    op.create_table(
        'harvests',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('roasting_batch_id', sa.Integer(), nullable=False),
        sa.Column('year', sa.Integer(), nullable=False),
        sa.Column('crop_age_years', sa.Integer(), nullable=False),
        sa.Column('variety', sa.String(length=100), nullable=False),
        sa.Column('species', sa.String(length=50), nullable=False),
        sa.Column('color', sa.String(length=50), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('roasting_batch_id'),
        sa.Index('ix_harvests_year', 'year'),
        sa.Index('ix_harvests_variety', 'variety'),
    )

    # Create main roasting_batches table
    op.create_table(
        'roasting_batches',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('origin_id', sa.Integer(), nullable=False),
        sa.Column('harvest_id', sa.Integer(), nullable=False),
        sa.Column('roast_profile_id', sa.Integer(), nullable=False),
        sa.Column('sensory_profile_id', sa.Integer()),
        sa.Column('processing_method', sa.String(length=50), nullable=False),
        sa.Column('green_bean_moisture_pct', sa.Float(), nullable=False),
        sa.Column('green_bean_category_1_defects', sa.Integer(), nullable=False),
        sa.Column('green_bean_category_2_defects', sa.Integer(), nullable=False),
        sa.Column('brew_method_category', sa.String(length=50), nullable=False),
        sa.Column('brew_drink', sa.String(length=100), nullable=False),
        sa.Column('quality_tier', sa.String(length=50), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['harvest_id'], ['harvests.id'], ),
        sa.ForeignKeyConstraint(['origin_id'], ['origins.id'], ),
        sa.ForeignKeyConstraint(['roast_profile_id'], ['roast_profiles.id'], ),
        sa.ForeignKeyConstraint(['sensory_profile_id'], ['sensory_profiles.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.Index('ix_roasting_batches_id', 'id'),
        sa.Index('ix_roasting_batches_quality_tier', 'quality_tier'),
        sa.Index('ix_roasting_batches_created_at', 'created_at'),
        sa.Index('ix_roasting_batches_quality_tier_created', 'quality_tier', 'created_at'),
    )

    # Create predictions table (depends on roasting_batches)
    op.create_table(
        'predictions',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('roasting_batch_id', sa.Integer(), nullable=False),
        sa.Column('model_id', sa.String(length=100), nullable=False),
        sa.Column('prediction_type', sa.String(length=50), nullable=False),
        sa.Column('predicted_value', sa.String(length=255), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['roasting_batch_id'], ['roasting_batches.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.Index('ix_predictions_id', 'id'),
        sa.Index('ix_predictions_roasting_batch_id', 'roasting_batch_id'),
        sa.Index('ix_predictions_model_id', 'model_id'),
        sa.Index('ix_predictions_prediction_type', 'prediction_type'),
        sa.Index('ix_predictions_created_at', 'created_at'),
    )


def downgrade() -> None:
    """Drop all tables in reverse order."""
    op.drop_table('predictions')
    op.drop_table('roasting_batches')
    op.drop_table('harvests')
    op.drop_table('roast_profiles')
    op.drop_table('sensory_profiles')
    op.drop_table('ml_models')
    op.drop_table('origins')
